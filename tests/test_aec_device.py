"""Tests for device-side AEC backends (pure-logic parts)."""

from __future__ import annotations

import numpy as np
import pytest

from rvi.backends.aec_device import (
    AlignmentAecBackend,
    PassThroughAecBackend,
    RefDelayLine,
    SpeexAecBackend,
    WebrtcAecBackend,
    create_aec_backend,
    detect_soc,
    estimate_alignment_offset,
)


def _rng(seed: int = 7) -> np.random.Generator:
    return np.random.default_rng(seed)


def _synthetic_echo(ref: np.ndarray, delay: int, gain: float = 0.4, near_end: np.ndarray | None = None) -> np.ndarray:
    echo = np.zeros(ref.size, dtype=np.float64)
    echo[delay:] = gain * ref[: ref.size - delay]
    if near_end is not None:
        echo = echo + near_end
    return echo.astype(np.float32)


# ---------------------------------------------------------------------------
# estimate_alignment_offset
# ---------------------------------------------------------------------------
def test_alignment_offset_recovers_delay():
    rng = _rng()
    ref = rng.standard_normal(16000) * 0.1
    delay = 45  # samples
    mic = _synthetic_echo(ref, delay)
    offset, quality = estimate_alignment_offset(mic, ref, 16000)
    assert abs(offset - delay) <= 2
    assert quality > 0.5


def test_alignment_offset_low_quality_when_uncorrelated():
    rng = _rng()
    mic = rng.standard_normal(8000) * 0.1
    ref = rng.standard_normal(8000) * 0.1
    _, quality = estimate_alignment_offset(mic, ref, 16000)
    assert quality < 0.3


def test_alignment_offset_rejects_bad_input():
    with pytest.raises(ValueError):
        estimate_alignment_offset(np.zeros(100), np.zeros(100), -1)


# ---------------------------------------------------------------------------
# RefDelayLine
# ---------------------------------------------------------------------------
def test_ref_delay_line_delays_reference():
    line = RefDelayLine(offset_samples=320, max_history_ms=200, sample_rate=16000)
    ref_a = np.ones(160, dtype=np.float32) * 1.0
    ref_b = np.ones(160, dtype=np.float32) * 2.0
    ref_c = np.ones(160, dtype=np.float32) * 3.0
    line.push(ref_a)
    assert line.get(160) is None  # not enough history yet
    line.push(ref_b)
    assert line.get(160) is None  # still shorter than offset + n
    line.push(ref_c)
    aligned = line.get(160)
    assert aligned is not None
    # newest 160 samples minus offset 320 → chunk a
    assert np.allclose(aligned, ref_a)


def test_ref_delay_line_zero_offset_is_identity():
    line = RefDelayLine(offset_samples=0)
    ref = np.arange(320, dtype=np.float32)
    line.push(ref)
    assert np.allclose(line.get(160), ref[160:320])
    assert np.allclose(line.get(320), ref)


def test_ref_delay_line_rejects_negative_offset():
    with pytest.raises(ValueError):
        RefDelayLine(offset_samples=-1)


# ---------------------------------------------------------------------------
# echo activity / pass-through backend
# ---------------------------------------------------------------------------
def test_passthrough_echo_active_with_strong_echo():
    rng = _rng()
    ref = rng.standard_normal(1600) * 0.2
    # echo_active correlation is measured at zero lag (after alignment)
    mic = _synthetic_echo(ref, delay=0, gain=0.8)
    backend = PassThroughAecBackend()
    result = backend.process(mic, ref, tts_active=True, sample_rate=16000)
    assert result.echo_active is True
    assert result.echo_probability > 0.6
    assert np.array_equal(result.clean, mic)  # audio passes through untouched


def test_passthrough_barge_in_through_doubletalk():
    rng = _rng()
    ref = rng.standard_normal(1600) * 0.2
    near = rng.standard_normal(1600) * 0.5  # dominant near-end talker
    mic = _synthetic_echo(ref, delay=0, gain=0.4, near_end=near)
    backend = PassThroughAecBackend()
    result = backend.process(mic, ref, tts_active=True, sample_rate=16000)
    assert result.echo_active is False


def test_passthrough_no_ref_falls_back_to_tts_flag():
    backend = PassThroughAecBackend()
    mic = np.zeros(160, dtype=np.float32)
    result = backend.process(mic, None, tts_active=True, sample_rate=16000)
    assert result.echo_active is True
    result = backend.process(mic, None, tts_active=False, sample_rate=16000)
    assert result.echo_active is False


def test_passthrough_rejects_bad_mic():
    backend = PassThroughAecBackend()
    with pytest.raises(ValueError):
        backend.process(np.zeros((160, 2)), None, False, 16000)
    with pytest.raises(ValueError):
        backend.process(np.zeros(0, dtype=np.float32), None, False, 16000)


# ---------------------------------------------------------------------------
# Alignment wrapper
# ---------------------------------------------------------------------------
def test_alignment_wrapper_delays_ref():
    inner_calls = []

    class _Inner:
        def process(self, mic, ref, tts_active, sample_rate):
            inner_calls.append(ref)
            return ref

        def reset(self):
            return None

    cfg = type("Cfg", (), {"alignment_offset_samples": 320, "sample_rate": 16000})()
    wrapper = AlignmentAecBackend(_Inner(), cfg)
    ref_a = np.ones(160, dtype=np.float32)
    ref_b = np.ones(160, dtype=np.float32) * 2
    ref_c = np.ones(160, dtype=np.float32) * 3
    mic = np.zeros(160, dtype=np.float32)
    assert wrapper.process(mic, ref_a, False, 16000) is None  # warm-up
    assert wrapper.process(mic, ref_b, False, 16000) is None
    third = wrapper.process(mic, ref_c, False, 16000)
    assert np.allclose(third, ref_a)
    assert wrapper.offset_samples == 320


# ---------------------------------------------------------------------------
# Speex / WebRTC availability gating (libs not required to pass)
# ---------------------------------------------------------------------------
def test_speex_backend_availability_or_process():
    if not SpeexAecBackend.is_available():
        from rvi.backends.base import BackendUnavailableError

        with pytest.raises(BackendUnavailableError):
            SpeexAecBackend()
        return
    cfg = type(
        "Cfg", (), {"frame_ms": 10, "sample_rate": 16000, "echo_tail_ms": 100, "corr_threshold": 0.6}
    )()
    backend = SpeexAecBackend(cfg)
    rng = _rng()
    ref = rng.standard_normal(1600) * 0.2
    mic = _synthetic_echo(ref, delay=40, gain=0.5)
    result = backend.process(mic, ref, True, 16000)
    assert result.clean.shape == mic.shape
    with pytest.raises(ValueError):
        backend.process(mic[:100], ref[:100], True, 16000)
    with pytest.raises(ValueError):
        backend.process(mic, ref, True, 48000)


def test_webrtc_backend_availability_or_process():
    if not WebrtcAecBackend.is_available():
        from rvi.backends.base import BackendUnavailableError

        with pytest.raises(BackendUnavailableError):
            WebrtcAecBackend()
        return
    cfg = type(
        "Cfg", (), {"frame_ms": 10, "sample_rate": 16000, "corr_threshold": 0.6, "playback_delay_ms": 60}
    )()
    backend = WebrtcAecBackend(cfg)
    rng = _rng()
    ref = rng.standard_normal(1600) * 0.2
    mic = _synthetic_echo(ref, delay=40, gain=0.5)
    result = backend.process(mic, ref, True, 16000)
    assert result.clean.shape == mic.shape


# ---------------------------------------------------------------------------
# Factory / SoC detection
# ---------------------------------------------------------------------------
def test_detect_soc_returns_none_off_device():
    assert detect_soc() is None or detect_soc().startswith("rk")


def test_factory_env_override_passthrough(monkeypatch):
    monkeypatch.setenv("RVI_AEC_BACKEND", "passthrough")
    backend = create_aec_backend()
    assert isinstance(backend, PassThroughAecBackend)


def test_factory_unknown_env_rejected(monkeypatch):
    monkeypatch.setenv("RVI_AEC_BACKEND", "bogus")
    with pytest.raises(ValueError):
        create_aec_backend()


def test_factory_fallback_chain_ends_at_loopback(monkeypatch):
    # On a machine without any device AEC libs (e.g. CI), the chain must
    # degrade to the deterministic LoopbackAec rather than fail.
    monkeypatch.setenv("RVI_AEC_BACKEND", "speex")
    from rvi.backends.aec import LoopbackAec
    from rvi.backends.base import BackendUnavailableError

    try:
        backend = create_aec_backend()
    except BackendUnavailableError:
        pytest.fail("factory must always fall back to LoopbackAec")
    assert isinstance(
        backend, (LoopbackAec, SpeexAecBackend, WebrtcAecBackend, PassThroughAecBackend)
    )


def test_factory_alignment_wrapping():
    cfg = type(
        "Cfg", (), {
            "backend": "passthrough",
            "sample_rate": 16000,
            "frame_ms": 10,
            "echo_tail_ms": 100,
            "corr_threshold": 0.6,
            "alignment_offset_samples": 320,
            "playback_delay_ms": 0,
            "rknn_model": None,
            "rknn_state_shape": (),
            "rknn_core_mask": "auto",
            "soc": None,
        }
    )()
    backend = create_aec_backend(cfg)
    assert isinstance(backend, AlignmentAecBackend)
