"""Deterministic tests for the optional ``rvi.tts`` package (MeloTTS + AEC)."""

from __future__ import annotations

import os
import subprocess
import sys
import time
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rvi.tts import (
    AudioChunk,
    AudioFormat,
    CancelToken,
    EchoReferenceBuffer,
    MeloTtsBackend,
    PlaybackAecSnapshot,
    TtsAecBridge,
    TtsAudio,
    TtsBackendError,
    TtsCancelledError,
    TtsConfig,
    TtsEvent,
    TtsHandle,
    TtsRequest,
    TtsSession,
    TtsState,
    TtsUnavailableError,
    TtsVoice,
    create_tts_backend,
    create_tts_session,
    resample_linear,
    slice_samples,
)

SR = 16000


def _wait_for(predicate, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return bool(predicate())


def _cfg(**overrides) -> TtsConfig:
    values = dict(
        sample_rate=SR,
        chunk_ms=20,
        playback_queue_ms=100,
        reference_ring_ms=1000,
        fade_out_ms=5,
    )
    values.update(overrides)
    return TtsConfig(**values)


# ---------------------------------------------------------------------------
# Import isolation / value objects / reference buffer
# ---------------------------------------------------------------------------
def test_importing_tts_package_does_not_import_melo() -> None:
    root = Path(__file__).resolve().parents[1]
    code = (
        "import sys\n"
        "import rvi.tts\n"
        "bad = [m for m in sys.modules if m == 'melo' or m.startswith('melo.')]\n"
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


def test_tts_value_objects_and_cancel_handle() -> None:
    assert AudioFormat().sample_rate == 16000
    with pytest.raises(ValueError):
        AudioFormat(sample_rate=0)
    with pytest.raises(ValueError):
        AudioFormat(channels=2)
    with pytest.raises(ValueError):
        AudioFormat(sample_dtype="int16")

    with pytest.raises(ValueError):
        TtsVoice("")
    with pytest.raises(ValueError):
        TtsVoice("v", sample_rate=0)

    req = TtsRequest("你好", extra={"a": 1})
    assert req.extra == {"a": 1} and req.language == "ZH"
    with pytest.raises(ValueError):
        TtsRequest("   ")
    with pytest.raises(ValueError):
        TtsRequest("x", speed=0.0)
    with pytest.raises(ValueError):
        TtsRequest("x", volume=1.2)
    with pytest.raises(ValueError):
        TtsRequest("x", extra=object())

    chunk = AudioChunk(np.ones(8, dtype=np.float32), SR, seq=0, is_final=True, text_span=(0, 2))
    assert chunk.samples.dtype == np.float32 and chunk.is_final
    with pytest.raises(ValueError):
        AudioChunk(np.ones(0, dtype=np.float32), SR)
    with pytest.raises(ValueError):
        AudioChunk(np.ones((2, 2), dtype=np.float32), SR)
    with pytest.raises(ValueError):
        AudioChunk(np.ones(8, dtype=np.float32), SR, seq=-1)
    with pytest.raises(ValueError):
        AudioChunk(np.ones(8, dtype=np.float32), SR, text_span=(2, 1))

    audio = TtsAudio(np.zeros(160, dtype=np.float32), SR)
    assert audio.duration_ms == 10
    with pytest.raises(ValueError):
        TtsAudio(np.array([np.nan], dtype=np.float32), SR)
    with pytest.raises(ValueError):
        TtsAudio(np.ones(4, dtype=np.float32), 0)

    with pytest.raises(ValueError):
        TtsEvent("unknown", "r1")
    with pytest.raises(ValueError):
        TtsEvent("started", "r1", at_sample=-1)
    assert TtsEvent("started", "r1").kind == "started"

    with pytest.raises(ValueError):
        PlaybackAecSnapshot(reference_quality="bad")
    with pytest.raises(ValueError):
        PlaybackAecSnapshot(ref=np.array([np.inf], dtype=np.float32))
    with pytest.raises(ValueError):
        PlaybackAecSnapshot(playback_epoch=-1)
    snap = PlaybackAecSnapshot(ref=np.zeros(4, dtype=np.float32), tts_active=True)
    ref_out, active_out = list(snap)
    assert ref_out is not None and ref_out.size == 4 and active_out is True

    token = CancelToken()
    assert token.cancelled is False
    token.raise_if_cancelled()
    token.cancel()
    assert token.cancelled is True
    with pytest.raises(TtsCancelledError):
        token.raise_if_cancelled()

    callbacks = []
    handle = TtsHandle("r1", cancel_callback=lambda h: callbacks.append(h))
    assert handle.request_id == "r1" and handle.done is False
    assert handle.wait(0.001) is False
    handle.cancel()
    handle.cancel()
    assert handle.cancelled is True and handle.done is False
    assert callbacks == [handle]
    assert handle._complete() is True
    assert handle.done and handle.wait(0.0) is True
    assert handle._complete() is False


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sample_rate": 0},
        {"chunk_ms": 0},
        {"playback_queue_ms": 10, "chunk_ms": 20},
        {"speed": 0.0},
        {"volume": 1.5},
        {"fade_out_ms": -1},
        {"aec_ref_delay_ms": -1.0},
        {"reference_ring_ms": 0},
        {"model_dir": 123},
        {"backend": ""},
    ],
)
def test_tts_config_rejects_invalid_values(kwargs) -> None:
    with pytest.raises(ValueError):
        TtsConfig(**kwargs)


def test_tts_config_derived_samples() -> None:
    cfg = TtsConfig(sample_rate=16000, chunk_ms=20, aec_ref_delay_ms=10.0)
    assert cfg.chunk_samples == 320
    assert cfg.ref_delay_samples == 160
    assert TtsConfig().enabled is False


def test_resample_linear_and_slice_samples() -> None:
    src = np.arange(100, dtype=np.float32)
    up = resample_linear(src, 1000, 2000)
    assert up.size == 200 and up[0] == 0.0
    down = resample_linear(src, 1000, 500)
    assert down.size == 50 and np.isfinite(down).all()
    same = resample_linear(src, 1000, 1000)
    assert same.size == 100 and same[0] == 0.0
    with pytest.raises(ValueError):
        resample_linear(np.zeros((2, 2), dtype=np.float32), 1000, 2000)
    with pytest.raises(ValueError):
        resample_linear(src, 0, 2000)

    chunks = slice_samples(
        np.arange(700, dtype=np.float32),
        chunk_samples=320,
        sample_rate=SR,
        text_length=4,
    )
    assert [c.samples.size for c in chunks] == [320, 320, 60]
    assert [c.seq for c in chunks] == [0, 1, 2]
    assert [c.is_final for c in chunks] == [False, False, True]
    assert chunks[-1].text_span == (0, 4)
    with pytest.raises(ValueError):
        slice_samples(np.zeros(0, dtype=np.float32), chunk_samples=320, sample_rate=SR)


def test_echo_reference_buffer_alignment_overlap_eviction_and_reset() -> None:
    with pytest.raises(ValueError):
        EchoReferenceBuffer(sample_rate=0)
    with pytest.raises(ValueError):
        EchoReferenceBuffer(capacity_ms=0)
    with pytest.raises(ValueError):
        EchoReferenceBuffer(capacity_ms=float("nan"))
    with pytest.raises(ValueError):
        EchoReferenceBuffer(ref_delay_samples=-1)
    with pytest.raises(ValueError):
        EchoReferenceBuffer(ref_delay_samples=1.5)

    buf = EchoReferenceBuffer(sample_rate=1000, capacity_ms=1000)
    assert buf.read_aligned(0, 10) is None
    with pytest.raises(ValueError):
        buf.on_played(-1, np.ones(4, dtype=np.float32))
    with pytest.raises(ValueError):
        buf.on_played(1.5, np.ones(4, dtype=np.float32))
    with pytest.raises(ValueError):
        buf.on_played(0, np.ones((2, 2), dtype=np.float32))
    with pytest.raises(ValueError):
        buf.on_played(0, np.array([np.nan], dtype=np.float32))

    buf.on_played(100, np.arange(50, dtype=np.float32))
    assert buf.earliest_sample == 100 and buf.latest_sample == 150
    assert buf.total_samples == 50
    got = buf.read_aligned(100, 50)
    assert got is not None and np.array_equal(got, np.arange(50, dtype=np.float32))
    assert buf.read_aligned(120, 50) is None  # extends past latest
    assert buf.read_aligned(0, 10) is None  # before earliest
    with pytest.raises(ValueError):
        buf.read_aligned(0, 0)
    with pytest.raises(ValueError):
        buf.read_aligned(0.5, 10)

    # Overlapping write replaces the overlapped region and merges adjacent data.
    buf.on_played(120, np.full(50, 9.0, dtype=np.float32))
    merged = buf.read_aligned(100, 70)
    assert merged is not None
    assert np.array_equal(merged[:20], np.arange(20, dtype=np.float32))
    assert np.allclose(merged[20:], 9.0)
    assert buf.earliest_sample == 100 and buf.latest_sample == 170
    assert buf.total_samples == 70

    # Delay compensation shifts the read start.
    delayed = EchoReferenceBuffer(sample_rate=1000, capacity_ms=1000, ref_delay_samples=10)
    delayed.on_played(100, np.ones(30, dtype=np.float32))
    assert delayed.read_aligned(110, 30) is not None
    assert delayed.read_aligned(100, 30) is None

    # Capacity eviction keeps the newest samples only.
    small = EchoReferenceBuffer(sample_rate=1000, capacity_ms=10)
    small.on_played(0, np.ones(5, dtype=np.float32))
    small.on_played(5, np.full(10, 2.0, dtype=np.float32))
    assert small.capacity_samples == 10
    assert small.earliest_sample == 5 and small.latest_sample == 15
    assert small.total_samples == 10
    assert small.read_aligned(0, 5) is None
    tail = small.read_aligned(5, 10)
    assert tail is not None and tail.size == 10 and np.allclose(tail, 2.0)

    buf.reset()
    assert buf.earliest_sample is None and buf.latest_sample is None
    assert buf.total_samples == 0
    assert buf.read_aligned(100, 10) is None


# ---------------------------------------------------------------------------
# TtsSession + fake backend/sink + AEC bridge
# ---------------------------------------------------------------------------
class _FakeBackend:
    def __init__(
        self,
        *,
        samples: np.ndarray | None = None,
        sample_rate: int = SR,
        supports_streaming: bool = False,
        stream_chunks=None,
        fail: BaseException | None = None,
    ) -> None:
        self._samples = (
            np.full(320, 0.2, dtype=np.float32)
            if samples is None
            else np.asarray(samples, dtype=np.float32)
        )
        self.sample_rate = int(sample_rate)
        self._supports_streaming = bool(supports_streaming)
        self._stream_chunks = list(stream_chunks or [])
        self.fail = fail
        self.loaded = 0
        self.closed = 0
        self.warmed = 0
        self.requests: list = []
        self.stream_calls = 0

    @property
    def name(self) -> str:
        return "fake-tts"

    @property
    def output_format(self) -> AudioFormat:
        return AudioFormat(sample_rate=self.sample_rate)

    @property
    def supports_streaming(self) -> bool:
        return self._supports_streaming

    def load(self, config):
        self.loaded += 1
        self.last_config = config

    def warmup(self):
        self.warmed += 1

    def list_voices(self):
        return (TtsVoice("fake", language="ZH", sample_rate=self.sample_rate),)

    def synthesize(self, request, cancel=None):
        self.requests.append(request)
        if self.fail is not None:
            raise self.fail
        if cancel is not None:
            cancel.raise_if_cancelled()
        return TtsAudio(samples=self._samples.copy(), sample_rate=self.sample_rate)

    def stream(self, request, cancel=None):
        self.stream_calls += 1
        for chunk in self._stream_chunks:
            if cancel is not None:
                cancel.raise_if_cancelled()
            yield chunk

    def close(self):
        self.closed += 1


class _FakeSink:
    def __init__(self, *, auto_finish: bool = True, start_cursor: int = 0) -> None:
        self._format = AudioFormat(sample_rate=SR)
        self.auto_finish = auto_finish
        self.is_playing = False
        self.opened: list = []
        self.started = 0
        self.stopped: list = []
        self.closed = 0
        self.writes: list = []
        self.callback = None
        self.on_write = None
        self.cursor = int(start_cursor)

    @property
    def format(self) -> AudioFormat:
        return self._format

    def open(self, fmt: AudioFormat) -> None:
        self.opened.append(fmt)

    def start(self) -> None:
        self.started += 1
        self.is_playing = True

    def write(self, chunk: AudioChunk) -> None:
        pos = self.cursor
        self.cursor += int(chunk.samples.size)
        self.writes.append(chunk.samples.copy())
        if self.callback is not None:
            self.callback(pos, chunk.samples.copy())
        if self.on_write is not None:
            self.on_write(chunk)
        if self.auto_finish:
            self.is_playing = False

    def stop(self, fade_out_ms: int = 0) -> None:
        self.stopped.append(int(fade_out_ms))
        self.is_playing = False

    def close(self) -> None:
        self.closed += 1

    def set_played_callback(self, callback) -> None:
        self.callback = callback

    def finish_playback(self) -> None:
        self.is_playing = False


def test_tts_session_speak_events_reference_and_aec_bridge() -> None:
    expected = np.full(320, 0.25, dtype=np.float32)
    backend = _FakeBackend(samples=expected, sample_rate=SR)
    sink = _FakeSink(auto_finish=False)
    events: list = []
    session = TtsSession(backend, sink, config=_cfg(), on_event=events.append)
    seen: list = []
    sink.on_write = lambda chunk: seen.append((session.is_tts_active, session.state))

    bridge = TtsAecBridge(session)
    before = bridge.snapshot_for_chunk(0, 320)
    assert before.ref is None
    assert before.tts_active is False
    assert before.reference_quality == "missing"
    assert before.playback_epoch == 0

    handle = session.speak(TtsRequest("你好"))
    assert handle.request_id == "tts-1"
    assert handle.done is False
    assert _wait_for(lambda: len(sink.writes) == 1)
    assert session.is_tts_active is True
    assert session.state == TtsState.PLAYING
    assert seen[-1][0] is True and seen[-1][1] == TtsState.PLAYING

    snap = bridge.snapshot_for_chunk(0, 320)
    assert snap.tts_active is True
    assert snap.reference_quality == "aligned"
    assert snap.playback_epoch == session.playback_epoch >= 1
    assert snap.ref is not None
    np.testing.assert_allclose(snap.ref, expected)
    assert session.reference_for_chunk(0, 320) is not None

    sink.finish_playback()
    assert session.wait(1.0) is True
    assert handle.wait(0.0) is True and handle.done is True
    assert handle.cancelled is False and handle.error is None
    assert session.is_tts_active is False
    assert _wait_for(
        lambda: [event.kind for event in events]
        == ["started", "playback_started", "finished"]
    )
    assert [event.kind for event in events] == [
        "started",
        "playback_started",
        "finished",
    ]
    assert all(event.request_id == "tts-1" for event in events)
    assert backend.loaded == 1

    # Second request reuses the loaded backend and explicit request_id.
    handle2 = session.speak(TtsRequest("再来", request_id="r2"))
    assert handle2.request_id == "r2"
    assert _wait_for(lambda: len(sink.writes) == 2)
    sink.finish_playback()
    assert session.wait(1.0) is True
    assert handle2.done and backend.loaded == 1
    assert _wait_for(
        lambda: [e.kind for e in session.events].count("finished") == 2
    )
    assert [e.kind for e in session.events].count("finished") == 2

    session.close()
    assert session.state == TtsState.CLOSED
    assert session.is_tts_active is False
    assert sink.closed == 1 and backend.closed == 1
    session.close()
    with pytest.raises(RuntimeError):
        session.speak(TtsRequest("after close"))


def test_tts_session_interrupt_queue_cancel_and_old_epoch_callback_drop() -> None:
    backend = _FakeBackend(samples=np.full(320, 0.3, dtype=np.float32))
    sink = _FakeSink(auto_finish=False)
    session = TtsSession(backend, sink, config=_cfg(fade_out_ms=7))
    h1 = session.speak(TtsRequest("一"))
    assert _wait_for(lambda: len(sink.writes) == 1)
    assert session.is_tts_active is True
    old_callback = sink.callback
    assert old_callback is not None
    epoch_before = session.playback_epoch

    h2 = session.speak(TtsRequest("二"), interrupt_current=False)
    assert h2.done is False
    h2.cancel()
    assert h2.cancelled is True and h2.done is True
    h3 = session.speak(TtsRequest("三"), interrupt_current=False)
    session.interrupt("barge_in")
    assert h1.cancelled is True and h1.done is True
    assert h3.cancelled is True and h3.done is True
    assert session.is_tts_active is False
    assert session.playback_epoch > epoch_before
    assert sink.stopped and sink.stopped[-1] == 7
    assert _wait_for(
        lambda: any(e.kind == "interrupted" for e in session.events)
    )
    interrupted = [e for e in session.events if e.kind == "interrupted"]
    assert len(interrupted) == 1
    assert interrupted[0].request_id == h1.request_id
    assert interrupted[0].detail == "barge_in"

    session.reference_buffer.reset()
    old_callback(0, np.ones(320, dtype=np.float32))
    assert session.reference_buffer.total_samples == 0
    assert session.reference_for_chunk(0, 320) is None
    session.close()


def test_tts_session_resampling_and_streaming_paths() -> None:
    src = np.full(800, 0.4, dtype=np.float32)
    backend = _FakeBackend(samples=src, sample_rate=8000)
    sink = _FakeSink(auto_finish=True)
    session = TtsSession(backend, sink, config=_cfg())
    handle = session.speak(TtsRequest("重采样"))
    assert session.wait(1.0) is True
    assert handle.done and handle.cancelled is False
    written = np.concatenate(sink.writes)
    assert written.size == 1600  # 800 @ 8k -> 1600 @ 16k
    assert session.reference_buffer.total_samples == 1600
    session.close()

    chunks_in = [
        AudioChunk(np.ones(160, dtype=np.float32) * 0.1, 8000, seq=0, is_final=False),
        AudioChunk(np.ones(160, dtype=np.float32) * 0.2, 8000, seq=1, is_final=True),
    ]
    stream_backend = _FakeBackend(
        supports_streaming=True,
        stream_chunks=chunks_in,
        sample_rate=8000,
    )
    stream_sink = _FakeSink(auto_finish=True)
    stream_session = TtsSession(stream_backend, stream_sink, config=_cfg())
    stream_handle = stream_session.speak(TtsRequest("流式", stream=True))
    assert stream_session.wait(1.0) is True
    assert stream_handle.done
    assert stream_backend.stream_calls == 1
    assert stream_backend.requests == []
    assert [chunk.size for chunk in stream_sink.writes] == [320, 320]
    stream_session.close()


def test_tts_session_backend_error_marks_handle_and_state() -> None:
    backend = _FakeBackend(fail=RuntimeError("boom"))
    sink = _FakeSink(auto_finish=True)
    session = TtsSession(backend, sink, config=_cfg())
    handle = session.speak(TtsRequest("失败"))
    assert session.wait(1.0) is True
    assert handle.done is True and handle.cancelled is False
    assert isinstance(handle.error, TtsBackendError)
    assert "boom" in str(handle.error)
    assert session.state == TtsState.ERROR
    assert session.is_tts_active is False
    assert _wait_for(lambda: any(e.kind == "error" for e in session.events))
    errors = [e for e in session.events if e.kind == "error"]
    assert len(errors) == 1 and errors[0].request_id == handle.request_id
    session.close()


def test_tts_session_close_cancels_pending_and_stops_playback() -> None:
    backend = _FakeBackend(samples=np.full(320, 0.2, dtype=np.float32))
    sink = _FakeSink(auto_finish=False)
    session = TtsSession(backend, sink, config=_cfg())
    h1 = session.speak(TtsRequest("一"))
    assert _wait_for(lambda: len(sink.writes) == 1)
    h2 = session.speak(TtsRequest("二"), interrupt_current=False)
    session.close()
    assert h1.cancelled and h1.done
    assert h2.cancelled and h2.done
    assert session.state == TtsState.CLOSED
    assert session.is_tts_active is False
    assert sink.closed == 1 and backend.closed == 1
    assert sink.stopped  # closing stopped active playback


def test_tts_aec_bridge_snapshot_dummy_and_attach_validation() -> None:
    bridge = TtsAecBridge()
    snap = bridge.snapshot_for_chunk(10, 20)
    assert snap.ref is None and snap.tts_active is False
    assert snap.reference_quality == "missing" and snap.playback_epoch == 0
    with pytest.raises(TypeError):
        bridge.attach(object())

    class DummySession:
        playback_epoch = 7
        is_tts_active = True

        def reference_for_chunk(self, start, n):
            return np.full(n, 0.5, dtype=np.float32)

    dummy = DummySession()
    bridge.attach(dummy)
    snap2 = bridge.snapshot_for_chunk(0, 4)
    assert snap2.tts_active is True
    assert snap2.reference_quality == "aligned"
    assert snap2.playback_epoch == 7
    assert snap2.ref is not None and np.allclose(snap2.ref, 0.5)
    assert bridge.session is dummy
    bridge.attach(None)
    assert bridge.snapshot_for_chunk(0, 4).reference_quality == "missing"


# ---------------------------------------------------------------------------
# MeloTTS adapter (fake factories, no real melo dependency)
# ---------------------------------------------------------------------------
def test_melotts_backend_metadata_lazy_and_missing_model_dir(tmp_path) -> None:
    backend = MeloTtsBackend(TtsConfig(model_dir=str(tmp_path / "missing")))
    assert backend.name == "melotts"
    assert backend.supports_streaming is False
    assert backend.output_format.sample_rate == 44100
    assert backend.output_format.channels == 1
    assert backend._loaded is False
    assert backend.list_voices()[0].voice_id == "ZH"
    with pytest.raises(TtsUnavailableError):
        backend.load()
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(TtsUnavailableError):
        MeloTtsBackend(TtsConfig(model_dir=str(empty))).load()
    with pytest.raises(ValueError):
        MeloTtsBackend(native_sample_rate=0)
    with pytest.raises(TypeError):
        MeloTtsBackend(config=object())  # type: ignore[arg-type]


def test_melotts_backend_fake_synthesize_mapping_resample_volume_and_stream(tmp_path) -> None:
    calls = []

    class FakeImpl:
        def __init__(self) -> None:
            self.hps = SimpleNamespace(data=SimpleNamespace(spk2id={"ZH": 0, "EN": 1}))
            self.closed = 0

        def synthesize(self, text, speaker_id, speed=1.0):
            calls.append((text, speaker_id, speed))
            return (np.full(1600, 0.4, dtype=np.float32), 44100)

        def close(self):
            self.closed += 1

    factory_calls = []

    def factory(config):
        impl = FakeImpl()
        factory_calls.append(config)
        return impl

    cfg = TtsConfig(model_dir=str(tmp_path), chunk_ms=20, sample_rate=16000)
    backend = MeloTtsBackend(cfg, tts_factory=factory, native_sample_rate=44100)
    backend.load(cfg)
    assert len(factory_calls) == 1
    assert {voice.voice_id for voice in backend.list_voices()} == {"ZH", "EN"}
    assert {voice.language for voice in backend.list_voices()} == {"ZH", "EN"}

    req = TtsRequest("你好", language="ZH", sample_rate=16000, speed=1.5, volume=0.5)
    audio = backend.synthesize(req)
    assert audio.sample_rate == 16000
    assert audio.samples.size == int(round(1600 * 16000 / 44100))
    assert np.allclose(audio.samples, 0.2, atol=1e-4)
    assert calls[-1] == ("你好", 0, 1.5)

    req_en = TtsRequest("hello", voice_id="en", sample_rate=16000)
    audio_en = backend.synthesize(req_en)
    assert audio_en.sample_rate == 16000
    assert calls[-1] == ("hello", 1, 1.0)

    with pytest.raises(TtsBackendError):
        backend.synthesize(TtsRequest("x", voice_id="unknown"))
    with pytest.raises(TypeError):
        backend.synthesize("not a request")  # type: ignore[arg-type]

    stream_request = TtsRequest(
        "流式", language="ZH", sample_rate=16000, volume=0.5
    )
    chunks = list(backend.stream(stream_request))
    assert len(chunks) >= 2
    assert all(c.sample_rate == 16000 and c.seq == i for i, c in enumerate(chunks))
    assert chunks[-1].is_final is True
    assert chunks[-1].text_span == (0, 2)
    np.testing.assert_allclose(np.concatenate([c.samples for c in chunks]), audio.samples)

    impl = backend._impl
    backend.close()
    assert backend._loaded is False and impl.closed == 1
    backend.synthesize(TtsRequest("重载", language="ZH", sample_rate=16000))
    assert len(factory_calls) == 2


def test_melotts_backend_fake_tts_to_file_fallback(tmp_path) -> None:
    created_paths = []

    class FileImpl:
        def tts_to_file(self, text, speaker_id, out_path, speed=1.0):
            created_paths.append((text, speaker_id, speed, out_path))
            rate = 8000
            n = 400
            signal = (np.sin(np.linspace(0, 20, n)) * 0.5 * 32767).astype("<i2")
            with wave.open(out_path, "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(rate)
                handle.writeframes(signal.tobytes())

    def factory():
        return FileImpl()

    backend = MeloTtsBackend(
        TtsConfig(model_dir=str(tmp_path), sample_rate=16000),
        tts_factory=factory,
        native_sample_rate=8000,
    )
    backend.load()
    audio = backend.synthesize(TtsRequest("文件", language="ZH", sample_rate=16000))
    assert audio.sample_rate == 16000
    assert audio.samples.size == 800
    assert np.isfinite(audio.samples).all()
    assert created_paths
    text, speaker, speed, path = created_paths[-1]
    assert text == "文件" and speed == 1.0
    assert not os.path.exists(path)
    backend.close()


def test_create_tts_backend_and_session_factories() -> None:
    with pytest.raises(TtsUnavailableError):
        create_tts_backend(TtsConfig(enabled=False))
    with pytest.raises(TtsUnavailableError):
        create_tts_backend(TtsConfig(enabled=True, backend="nope"))
    backend = create_tts_backend(TtsConfig(enabled=True, backend="melotts"))
    assert isinstance(backend, MeloTtsBackend)
    sink = _FakeSink(auto_finish=True)
    session = create_tts_session(backend, sink, config=_cfg())
    assert isinstance(session, TtsSession)
    session.close()
