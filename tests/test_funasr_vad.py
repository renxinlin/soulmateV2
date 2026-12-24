"""Contract tests for the FunASR FSMN-VAD streaming adapter (fake model)."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from rvi.backends.base import BackendUnavailableError
from rvi.backends.funasr_vad import FsmnVadBackend

FRAME = 160


class FakeVadModel:
    def __init__(self, values=None) -> None:
        self.values = list(values or [])
        self.calls = []

    def generate(
        self, input=None, cache=None, is_final=False, chunk_size=None, dynamic_silence=None
    ):
        self.calls.append(
            {
                "input_len": int(np.asarray(input).size),
                "cache": None if cache is None else dict(cache),
                "is_final": bool(is_final),
                "chunk_size": chunk_size,
                "dynamic_silence": dynamic_silence,
            }
        )
        value = self.values.pop(0) if self.values else []
        return [{"value": value, "cache": {"call": len(self.calls)}}]


def _fine(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * 16000), dtype=np.float32)


def _frame() -> np.ndarray:
    return np.ones(FRAME, dtype=np.float32) * 0.1


def test_fsmn_vad_complete_event_and_chunk_latency() -> None:
    model = FakeVadModel([[[0, 110]]])
    vad = FsmnVadBackend(model=model)
    outs = []
    for i in range(40):
        outs.append(vad.process_frame(_frame(), i * FRAME, (i + 1) * FRAME, False))
    # First 19 frames are buffered: no model call and no output.
    assert all(o is None for o in outs[:19])
    # 40 frames form two complete 20-frame chunks -> two model calls.
    assert len(model.calls) == 2
    assert model.calls[0]["chunk_size"] == 200
    assert model.calls[0]["dynamic_silence"] is False
    assert model.calls[0]["input_len"] == 20 * FRAME
    assert model.calls[0]["is_final"] is False
    assert model.calls[1]["cache"] == {"call": 1}

    non_none = [o for o in outs if o is not None]
    # Frames 0..19 output during calls 20..39, plus frame 20 at call 40.
    assert len(non_none) == 21
    assert [o.start_sample for o in non_none] == [i * FRAME for i in range(21)]
    # Complete segment [0, 110ms] -> frames 0..10 speech, rest silence.
    assert all(o.is_speech for o in non_none[:11])
    assert all(not o.is_speech for o in non_none[11:])
    assert non_none[0].probability == 1.0

    rest = vad.flush()
    assert model.calls[-1]["is_final"] is True
    assert all(o.start_sample == (21 + i) * FRAME for i, o in enumerate(rest))
    # Frames 21..39 correspond to call-2 empty result with no carry.
    assert all(not o.is_speech for o in rest)
    assert len(non_none) + len(rest) == 40
    assert vad.flush() == []


def test_fsmn_vad_open_start_and_end_events() -> None:
    model = FakeVadModel([[[50, -1]], [[-1, 280]]])
    vad = FsmnVadBackend(model=model)
    outs = []
    for i in range(40):
        outs.append(vad.process_frame(_frame(), i * FRAME, (i + 1) * FRAME, False))
    non_none = [o for o in outs if o is not None]
    assert len(non_none) == 21
    # Labels 0..4 false, 5..19 true after call 1 ([50, -1]).
    assert all(not o.is_speech for o in non_none[:5])
    assert all(o.is_speech for o in non_none[5:])
    rest = vad.flush()
    assert len(rest) == 19
    # Second event ends at 280ms -> frames 21..27 true, 28..39 false.
    assert all(o.is_speech for o in rest[:7])
    assert all(not o.is_speech for o in rest[7:])
    assert len(non_none) + len(rest) == 40
    # Two chunk calls during streaming plus one final call on flush.
    assert len(model.calls) == 3
    assert model.calls[1]["cache"] == {"call": 1}
    assert model.calls[2]["is_final"] is True
    assert vad.flush() == []


def test_fsmn_vad_flush_processes_partial_chunk_and_threads_cache() -> None:
    model = FakeVadModel([[[0, -1]], [[-1, 300]]])
    vad = FsmnVadBackend(model=model)
    outs = []
    for i in range(45):
        outs.append(vad.process_frame(_frame(), i * FRAME, (i + 1) * FRAME, False))
    rest = vad.flush()
    frames = [o for o in outs if o is not None] + rest
    assert len(frames) == 45
    assert all(f.is_speech for f in frames[:30])
    assert all(not f.is_speech for f in frames[30:])
    assert len(model.calls) == 3
    assert model.calls[2]["is_final"] is True
    assert model.calls[2]["input_len"] == 5 * FRAME
    assert model.calls[1]["cache"] == {"call": 1}
    assert model.calls[2]["cache"] == {"call": 2}
    assert [f.start_sample for f in frames] == [i * FRAME for i in range(45)]
    assert vad.flush() == []


def test_fsmn_vad_exact_multiple_flush_calls_final_and_closes_open_segment() -> None:
    model = FakeVadModel([[[0, -1]]])
    vad = FsmnVadBackend(model=model)
    outs = [vad.process_frame(_frame(), i * FRAME, (i + 1) * FRAME, False) for i in range(20)]
    rest = vad.flush()
    assert len(model.calls) == 2
    assert model.calls[1]["is_final"] is True
    assert model.calls[1]["input_len"] == 0
    frames = [o for o in outs if o is not None] + rest
    assert len(frames) == 20
    assert all(f.is_speech for f in frames)
    assert frames[-1].start_sample == 19 * FRAME
    assert vad.flush() == []


def test_fsmn_vad_validation_and_reset() -> None:
    with pytest.raises(ValueError):
        FsmnVadBackend(chunk_ms=205)
    with pytest.raises(ValueError):
        FsmnVadBackend(frame_ms=0)
    model = FakeVadModel([[[0, 50]]])
    vad = FsmnVadBackend(model=model)
    with pytest.raises(ValueError):
        vad.process_frame(np.zeros(0, dtype=np.float32), 0, 0, False)
    with pytest.raises(ValueError):
        vad.process_frame(np.zeros((2, 2), dtype=np.float32), 0, 0, False)
    # Prime one frame then reset should discard pending audio and processed state.
    vad.process_frame(_frame(), 0, FRAME, False)
    vad.reset()
    assert vad.flush() == []
    assert vad._processed_frames == 0
    vad.process_frame(_frame(), 0, FRAME, False)
    with pytest.raises(ValueError):
        vad.process_frame(_frame()[:80], FRAME, FRAME + 80, False)


@pytest.mark.skipif(importlib.util.find_spec("funasr") is not None, reason="funasr installed")
def test_fsmn_vad_missing_dependency_is_unavailable() -> None:
    vad = FsmnVadBackend()
    for i in range(20):
        try:
            vad.process_frame(_frame(), i * FRAME, (i + 1) * FRAME, False)
        except BackendUnavailableError as exc:
            assert "funasr" in str(exc).lower() or "FunASR" in str(exc)
            break
    else:  # pragma: no cover
        pytest.fail("BackendUnavailableError was not raised")
