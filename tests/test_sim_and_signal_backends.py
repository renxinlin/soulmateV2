"""Unit tests for simulation audio helpers and signal backends."""

from __future__ import annotations

import numpy as np
import pytest

from rvi.backends.aec import LoopbackAec
from rvi.backends.sim import (
    AsrScriptEntry,
    ScriptedAsrBackend,
    ScriptedDiarizationBackend,
    SpectralBssBackend,
    SpectralTseBackend,
    SpectralVoiceprintBackend,
    VOICE_FREQUENCIES,
    classify_voice,
    mix_voices,
    place_voice,
    spectral_features,
    synth_voice,
)
from rvi.backends.vad import EnergyVadBackend

SR = 16000


def _ms(value: float) -> int:
    return int(round(value * SR / 1000.0))


def test_synth_voice_and_place_voice() -> None:
    a = synth_voice("alice", 500)
    assert a.dtype == np.float32
    assert a.shape == (_ms(500),)
    assert abs(float(a[0])) < 1e-4
    assert abs(float(a[-1])) < 1e-4
    assert 0.05 < float(np.sqrt(np.mean(a * a))) < 0.2

    buf = np.zeros(_ms(1000), dtype=np.float32)
    place_voice(buf, "alice", 500, 1500)
    assert np.all(buf[: _ms(500)] == 0.0)
    assert np.max(np.abs(buf[_ms(500) :])) > 0.1
    assert np.all(buf[-1:] == 0.0)  # fades at clipped end

    placed = np.zeros(_ms(500), dtype=np.float32)
    place_voice(placed, "alice", 0, 200)
    assert np.max(np.abs(placed[_ms(200) :])) == 0.0
    place_voice(buf, "alice", 2000, 3000)  # entirely past the end: no-op

    mixed = mix_voices([("alice", 0.2), ("bob", 0.1)], 300)
    assert mixed.shape == (_ms(300),)
    assert float(np.sqrt(np.mean(mixed * mixed))) > 0.05

    with pytest.raises(ValueError):
        synth_voice("nobody", 100)
    with pytest.raises(ValueError):
        synth_voice((0.0,), 100)
    with pytest.raises(ValueError):
        synth_voice((9000.0,), 100)
    with pytest.raises(ValueError):
        synth_voice([], 100)
    with pytest.raises(ValueError):
        place_voice(buf, "alice", 300, 300)
    assert synth_voice("alice", 0).size == 0
    with pytest.raises(ValueError):
        place_voice(np.zeros((2, 2), dtype=np.float32), "alice", 0, 100)


def test_spectral_features_and_classification() -> None:
    a = synth_voice("alice", 500)
    f1 = spectral_features(a)
    f2 = spectral_features(a)
    assert f1.shape == (24,)
    assert f1.dtype == np.float32
    np.testing.assert_array_equal(f1, f2)
    assert float(np.linalg.norm(f1)) == pytest.approx(1.0, abs=1e-5)
    for name in VOICE_FREQUENCIES:
        voice, score = classify_voice(synth_voice(name, 500))
        assert voice == name
        assert score > 0.9
    assert classify_voice(np.zeros(100, dtype=np.float32)) == (None, 0.0)

    vp = SpectralVoiceprintBackend()
    emb = vp.extract(a)
    assert emb.shape == (24,)
    with pytest.raises(ValueError):
        vp.extract(np.zeros(0, dtype=np.float32))
    with pytest.raises(ValueError):
        vp.extract(a, sample_rate=8000)


def test_tse_extracts_target_from_mix() -> None:
    n = _ms(1500)
    mix = np.zeros(n, dtype=np.float32)
    place_voice(mix, "alice", 0, 1500)
    place_voice(mix, "bob", 300, 1500)
    vp = SpectralVoiceprintBackend()
    cue_alice = vp.extract(synth_voice("alice", 500))
    cue_bob = vp.extract(synth_voice("bob", 500))
    tse = SpectralTseBackend()
    out = tse.extract(mix, cue_alice)
    assert out.shape == mix.shape
    assert np.all(np.isfinite(out))
    voice, score = classify_voice(out)
    assert voice == "alice"
    assert score > 0.85
    emb = vp.extract(out)
    assert float(np.dot(emb, cue_alice)) > float(np.dot(emb, cue_bob)) + 0.2

    # Extract bob from the same mix: the mask follows the cue.
    out_bob = tse.extract(mix, cue_bob)
    assert classify_voice(out_bob)[0] == "bob"

    with pytest.raises(ValueError):
        tse.extract(np.zeros(0, dtype=np.float32), cue_alice)
    with pytest.raises(ValueError):
        tse.extract(mix, cue_alice[:5])
    with pytest.raises(ValueError):
        tse.extract(mix, np.zeros(24, dtype=np.float32))
    with pytest.raises(ValueError):
        tse.extract(np.array([np.nan] * 100, dtype=np.float32), cue_alice)
    with pytest.raises(ValueError):
        tse.extract(mix, np.zeros(24, dtype=np.float32) - 1.0)
    with pytest.raises(ValueError):
        tse.extract(mix, cue_alice, sample_rate=8000)
    bad_cue = cue_alice.copy()
    bad_cue[0] = np.nan
    with pytest.raises(ValueError):
        tse.extract(mix, bad_cue)


def test_bss_separates_two_synthetic_voices() -> None:
    n = _ms(1800)
    mix = np.zeros(n, dtype=np.float32)
    place_voice(mix, "alice", 0, 1800)
    place_voice(mix, "bob", 200, 1800)
    bss = SpectralBssBackend()
    sources = bss.separate(mix, max_sources=2)
    assert len(sources) == 2
    voices = [classify_voice(s.audio)[0] for s in sources]
    assert set(voices) == {"alice", "bob"}
    assert all(0.0 < s.confidence <= 1.0 for s in sources)
    assert max(s.confidence for s in sources) == pytest.approx(1.0)

    only_one = bss.separate(mix, max_sources=1)
    assert len(only_one) == 1
    assert classify_voice(only_one[0].audio)[0] == "alice"

    assert bss.separate(np.zeros(_ms(500), dtype=np.float32)) == []
    with pytest.raises(ValueError):
        bss.separate(np.zeros(0, dtype=np.float32))
    with pytest.raises(ValueError):
        bss.separate(np.zeros((2, 2), dtype=np.float32))
    with pytest.raises(ValueError):
        bss.separate(np.array([np.inf] * 100, dtype=np.float32))
    with pytest.raises(ValueError):
        bss.separate(mix, sample_rate=8000)
    with pytest.raises(ValueError):
        bss.separate(mix, max_sources=0)


def test_scripted_diarization() -> None:
    backend = ScriptedDiarizationBackend([(0, 2000, 0), (500, 1500, 2)], max_speakers=8)
    chunk = np.zeros(_ms(320), dtype=np.float32)
    res = backend.process_chunk(chunk, 0)
    assert len(res) == 1
    r = res[0]
    assert r.start_sample == 0
    assert r.frame_hop_samples == 160
    assert r.probs.shape == (32, 8)
    assert r.is_final is False
    assert r.probs[0, 0] == pytest.approx(0.99)
    assert r.probs[0, 2] == pytest.approx(0.01)
    # Frame at 500 ms (index 50 of the next chunk) activates slot 2.
    res2 = backend.process_chunk(np.zeros(_ms(320), dtype=np.float32), _ms(320))
    assert res2[0].probs[50 - 32, 2] == pytest.approx(0.99)
    assert res2[0].probs[50 - 32, 0] == pytest.approx(0.99)
    assert backend.flush() == []
    assert backend.reset() is None
    assert backend.process_chunk(np.zeros(10, dtype=np.float32), 0) == []
    with pytest.raises(ValueError):
        backend.process_chunk(np.zeros((2, 2), dtype=np.float32), 0)
    with pytest.raises(ValueError):
        ScriptedDiarizationBackend([(0, 100, 0)], max_speakers=0)
    with pytest.raises(ValueError):
        ScriptedDiarizationBackend([(100, 100, 0)])
    with pytest.raises(ValueError):
        ScriptedDiarizationBackend([(0, 100, 8)])
    with pytest.raises(ValueError):
        ScriptedDiarizationBackend([(0, 100, -1)])


def test_scripted_asr_voice_and_time_selection() -> None:
    n = _ms(2000)
    mix = np.zeros(n, dtype=np.float32)
    place_voice(mix, "alice", 0, 2000)
    place_voice(mix, "bob", 500, 2000)
    entries = [
        AsrScriptEntry("alice", 0, 2000, "你好小伴", language="zh", emotion="happy"),
        {"speaker": "bob", "start_ms": 500, "end_ms": 2000, "text": "我也在", "events": ["laugh"]},
        (None, 0, 2000, "任意文本"),
    ]
    asr = ScriptedAsrBackend(entries)
    vp = SpectralVoiceprintBackend()
    assert asr.transcribe(synth_voice("alice", 1000), 0, _ms(1000)).text == "你好小伴"
    assert asr.calls[-1]["confident_voice"] == "alice"
    bob_res = asr.transcribe(synth_voice("bob", 1000), 0, _ms(1000))
    assert bob_res.text == "我也在"
    assert bob_res.events == ("laugh",)

    # Mixed audio is below voice confidence: fall back to max time overlap.
    mixed_res = asr.transcribe(mix, 0, _ms(2000))
    assert mixed_res.text == "你好小伴"
    assert asr.calls[-1]["confident_voice"] is None
    # Time overlap selects an entry even without confident voice.
    later = asr.transcribe(mix[_ms(1200) : _ms(2000)], _ms(1200), _ms(2000))
    assert later.text in {"你好小伴", "我也在", "任意文本"}
    assert len(asr.calls) == 4
    assert asr.calls[-1]["audio"].shape == mix[_ms(1200) : _ms(2000)].shape
    assert asr.calls[-1]["start_sample"] == _ms(1200)

    quiet = ScriptedAsrBackend(default_text="")
    assert quiet.transcribe(synth_voice("alice", 200), 0, _ms(200)).text == ""
    with pytest.raises(ValueError):
        asr.transcribe(np.zeros(0, dtype=np.float32), 0, 100)
    with pytest.raises(ValueError):
        asr.transcribe(np.zeros(100, dtype=np.float32), 0, 100, sample_rate=8000)
    with pytest.raises(ValueError):
        asr.transcribe(np.zeros((2, 2), dtype=np.float32), 0, 100)
    with pytest.raises(ValueError):
        ScriptedAsrBackend([("a", 0, 100)])
    with pytest.raises(TypeError):
        ScriptedAsrBackend([123])


def test_loopback_aec_paths() -> None:
    aec = LoopbackAec()
    n = _ms(500)
    voice = synth_voice("alice", 500)
    # No reference: echo risk mirrors tts_active.
    res = aec.process(voice, None, True, SR)
    assert res.echo_active is True
    assert res.echo_probability == 1.0
    assert res.erle_db == 0.0
    np.testing.assert_array_equal(res.clean, voice)
    res_off = aec.process(voice, None, False, SR)
    assert res_off.echo_active is False
    assert res_off.echo_probability == 0.0

    # Zero reference: nothing to cancel.
    res_zero = aec.process(voice, np.zeros(n, dtype=np.float32), True, SR)
    assert res_zero.echo_active is False
    assert res_zero.erle_db == 0.0

    # Pure echo: cancelled clean and flagged active.
    ref = np.zeros(n, dtype=np.float32)
    place_voice(ref, "robot", 0, 500, SR, amplitude=0.25)
    mic_echo = (0.7 * ref).astype(np.float32)
    res_echo = aec.process(mic_echo, ref, True, SR)
    assert res_echo.echo_active is True
    assert res_echo.echo_probability > 0.95
    assert res_echo.erle_db > 20.0
    assert float(np.sqrt(np.mean(res_echo.clean ** 2))) < 1e-4

    # Exact half-gain echo cancels to zero; ERLE must still report the cap.
    res_exact = aec.process((0.5 * ref).astype(np.float32), ref, True, SR)
    assert res_exact.echo_active is True
    assert res_exact.erle_db > 20.0
    assert float(np.sqrt(np.mean(res_exact.clean ** 2))) < 1e-4

    # Near-end dominant: echo flag drops, near-end speech remains in clean.
    near = synth_voice("alice", 500, amplitude=0.25)
    mic_mix = (0.4 * ref + near).astype(np.float32)
    res_mix = aec.process(mic_mix, ref, True, SR)
    assert res_mix.echo_active is False
    assert res_mix.echo_probability < 0.6
    assert classify_voice(res_mix.clean)[0] == "alice"

    # Echo-coupled weak residual remains flagged active.
    weak_near = synth_voice("alice", 500, amplitude=0.05)
    res_weak = aec.process((ref + weak_near).astype(np.float32), ref, True, SR)
    assert res_weak.echo_active is True
    assert res_weak.echo_probability > 0.8

    assert aec.reset() is None
    with pytest.raises(ValueError):
        aec.process(np.zeros(0, dtype=np.float32), None, False, SR)
    with pytest.raises(ValueError):
        aec.process(np.zeros(10, dtype=np.float32), np.zeros(5, dtype=np.float32), True, SR)
    with pytest.raises(ValueError):
        aec.process(np.zeros(10, dtype=np.float32), None, False, 0)
    with pytest.raises(ValueError):
        aec.process(np.array([np.nan] * 10, dtype=np.float32), None, False, SR)
    with pytest.raises(ValueError):
        aec.process(np.zeros(10, dtype=np.float32), np.array([np.nan] * 10, dtype=np.float32), True, SR)
    with pytest.raises(ValueError):
        LoopbackAec(corr_threshold=0.0)
    with pytest.raises(ValueError):
        LoopbackAec(max_gain=0.0)


def test_energy_vad_behavior() -> None:
    vad = EnergyVadBackend()
    silence = np.zeros(160, dtype=np.float32)
    out = vad.process_frame(silence, 0, 160, False)
    assert out is not None and out.is_speech is False and out.probability == 0.0
    assert out.start_sample == 0 and out.end_sample == 160

    frame = synth_voice("alice", 10)
    speech = vad.process_frame(frame, 160, 320, False)
    assert speech is not None and speech.is_speech is True and speech.probability > 0.0

    # Echo risk: raw speech is still reported so the engine can count it.
    gated = vad.process_frame(frame, 320, 480, True)
    assert gated is not None and gated.is_speech is True and gated.probability == 0.0
    floor_before = vad.noise_floor
    quiet = vad.process_frame(silence, 480, 640, True)
    assert quiet.is_speech is False and quiet.probability == 0.0
    assert vad.noise_floor == floor_before

    assert vad.flush() == []
    vad.noise_floor = 0.5
    assert vad.reset() is None
    assert vad.noise_floor == vad.initial_noise_floor
    with pytest.raises(ValueError):
        vad.process_frame(np.zeros(0, dtype=np.float32), 0, 0, False)
    with pytest.raises(ValueError):
        vad.process_frame(np.zeros((2, 2), dtype=np.float32), 0, 0, False)
    with pytest.raises(ValueError):
        EnergyVadBackend(min_threshold=0)
    with pytest.raises(ValueError):
        EnergyVadBackend(noise_multiplier=0)
    with pytest.raises(ValueError):
        EnergyVadBackend(initial_noise_floor=-1)
    with pytest.raises(ValueError):
        EnergyVadBackend(floor_alpha=0)
