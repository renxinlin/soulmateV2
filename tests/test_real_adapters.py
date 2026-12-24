"""Contract tests for real-model adapters using injected fake objects."""

from __future__ import annotations

import importlib.util
from types import SimpleNamespace

import numpy as np
import pytest

from rvi.backends.base import BackendUnavailableError
from rvi.backends.mossformer2_bss import MossFormer2BssBackend
from rvi.backends.nemotron_diarization import NemotronDiarizationBackend
from rvi.backends.sensevoice import SenseVoiceAsrBackend, parse_sensevoice_raw
from rvi.backends.voiceprint_onnx import OnnxVoiceprintBackend
from rvi.backends.wesep_tse import WesepOnlineBsrnnBackend
from rvi.types import BssSource


# ---------------------------------------------------------------------------
# SenseVoice
# ---------------------------------------------------------------------------
class FakeSenseVoiceModel:
    def __init__(self, result) -> None:
        self.result = result
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append(dict(kwargs))
        return self.result


def _strip_tags(raw: str) -> str:
    import re

    return re.sub(r"<\|[^|]+\|>", "", raw).strip()


def test_parse_sensevoice_raw_tags() -> None:
    raw = "<|zh|><|HAPPY|><|Speech|><|withitn|>你好<|Laughter|><|bgm|><|withitn|>"
    assert parse_sensevoice_raw(raw) == ("zh", "happy", ("speech", "laughter", "bgm"))
    assert parse_sensevoice_raw("") == ("", "", ())
    assert parse_sensevoice_raw("<|en|><|SAD|><|woitn|>hi") == ("en", "sad", ())
    assert parse_sensevoice_raw("<|ja|><|emo_unknown|><|nospeech|>x") == (
        "ja",
        "emo_unknown",
        (),
    )
    # Only the first language/emotion tag is used.
    assert parse_sensevoice_raw("<|ko|><|zh|><|neutral|><|sad|>x") == ("ko", "neutral", ())


def test_sensevoice_adapter_with_fake_model() -> None:
    raw = "<|zh|><|HAPPY|><|Speech|><|withitn|>你好世界"
    model = FakeSenseVoiceModel([{"text": raw}])
    backend = SenseVoiceAsrBackend(model=model, postprocess=_strip_tags)
    audio = np.ones(1600, dtype=np.float32) * 0.1
    result = backend.transcribe(audio, 0, 1600)
    assert result.text == "你好世界"
    assert result.language == "zh"
    assert result.emotion == "happy"
    assert result.events == ("speech",)
    call = model.calls[0]
    assert call["language"] == "auto"
    assert call["use_itn"] is True
    assert call["batch_size_s"] == 60
    np.testing.assert_array_equal(call["input"], audio)
    assert call["input"].dtype == np.float32

    # Postprocess errors fall back to tag stripping.
    def boom(_raw: str) -> str:
        raise RuntimeError("postprocess failed")

    backend_boom = SenseVoiceAsrBackend(model=FakeSenseVoiceModel([{"text": raw}]), postprocess=boom)
    res2 = backend_boom.transcribe(audio, 0, 1600)
    assert res2.text == "你好世界"
    assert res2.language == "zh"
    assert res2.emotion == "happy"

    # Model returning a plain string or an object with .text is supported.
    backend_str = SenseVoiceAsrBackend(
        model=FakeSenseVoiceModel("<|en|><|NEUTRAL|>hello"), postprocess=_strip_tags
    )
    res3 = backend_str.transcribe(audio, 0, 1600)
    assert res3.text == "hello" and res3.language == "en"
    assert SenseVoiceAsrBackend._extract_text([]) == ""
    assert SenseVoiceAsrBackend._extract_text(SimpleNamespace(text="<|zh|>x")) == "<|zh|>x"
    assert SenseVoiceAsrBackend._extract_text([{"text": "a"}]) == "a"

    with pytest.raises(ValueError):
        backend.transcribe(np.zeros(0, dtype=np.float32), 0, 0)
    with pytest.raises(ValueError):
        backend.transcribe(np.array([np.nan], dtype=np.float32), 0, 1)
    with pytest.raises(ValueError):
        backend.transcribe(audio, 0, 1600, sample_rate=8000)
    with pytest.raises(ValueError):
        SenseVoiceAsrBackend(batch_size_s=0)


def test_sensevoice_fallback_postprocess_without_funasr() -> None:
    if importlib.util.find_spec("funasr") is not None:
        pytest.skip("funasr installed; fallback path not guaranteed")
    raw = "<|zh|><|NEUTRAL|><|withitn|>你好"
    backend = SenseVoiceAsrBackend(model=FakeSenseVoiceModel([{"text": raw}]))
    result = backend.transcribe(np.ones(160, dtype=np.float32) * 0.1, 0, 160)
    assert result.text == "你好"
    assert result.language == "zh"


@pytest.mark.skipif(importlib.util.find_spec("funasr") is not None, reason="funasr installed")
def test_sensevoice_missing_dependency_is_unavailable() -> None:
    backend = SenseVoiceAsrBackend()
    with pytest.raises(BackendUnavailableError) as info:
        backend.transcribe(np.ones(160, dtype=np.float32) * 0.1, 0, 160)
    assert "SenseVoice" in str(info.value) or "FunASR" in str(info.value)


# ---------------------------------------------------------------------------
# Nemotron diarization
# ---------------------------------------------------------------------------
class FakeNemotronProcessor:
    def __init__(self, first=1600, step_frames=2, chunk_samples=800, hop=160) -> None:
        self.modes = []
        self.calls = []
        self.num_samples_first_audio_chunk = first
        self.num_mel_frames_per_step = step_frames
        self.num_samples_per_audio_chunk = chunk_samples
        self._hop = hop

    def set_streaming_mode(self, mode: str) -> None:
        self.modes.append(mode)

    def audio_chunk_start(self, mel_frame_idx: int) -> int:
        return int(mel_frame_idx) * self._hop

    def __call__(self, chunk, **kwargs):
        self.calls.append({"len": int(np.asarray(chunk).size), "kwargs": dict(kwargs)})
        return {"chunk": np.array(chunk, dtype=np.float32), "kw": dict(kwargs)}


class FakeNemotronModel:
    def __init__(self, probs_mode: bool = False) -> None:
        self.calls = []
        self.probs_mode = probs_mode

    def __call__(self, speaker_cache=None, **inputs):
        kw = inputs["kw"]
        self.calls.append(
            {
                "len": int(inputs["chunk"].size),
                "is_first": kw.get("is_first_audio_chunk"),
                "is_last": bool(kw.get("is_last_audio_chunk", False)),
                "sampling_rate": kw.get("sampling_rate"),
                "is_streaming": kw.get("is_streaming"),
                "speaker_cache": speaker_cache,
            }
        )
        if self.probs_mode:
            logits = np.full((1, 2, 8), 0.9, dtype=np.float32)
            logits[0, 1, :] = 0.2
        else:
            logits = np.zeros((1, 2, 8), dtype=np.float32)
            logits[0, 0, 0] = 2.0
            logits[0, 1, 1] = -2.0
        return SimpleNamespace(logits=logits, speaker_cache={"step": len(self.calls)})


def test_nemotron_streaming_schedule_and_cache() -> None:
    processor = FakeNemotronProcessor()
    model = FakeNemotronModel()
    backend = NemotronDiarizationBackend(
        model=model, processor=processor, streaming_mode="very_low_latency"
    )
    assert processor.modes == ["very_low_latency"]
    assert backend.streaming_latency_ms == 640.0

    r1 = backend.process_chunk(np.zeros(1600, dtype=np.float32), 0)
    assert len(r1) == 3
    assert [r.start_sample for r in r1] == [0, 320, 640]
    assert all(r.frame_hop_samples == 160 and not r.is_final for r in r1)
    assert r1[0].probs.shape == (2, 8)
    assert r1[0].probs[0, 0] == pytest.approx(1.0 / (1.0 + np.exp(-2.0)), rel=1e-4)
    assert r1[0].probs[0, 1] == pytest.approx(0.5, rel=1e-4)
    assert r1[0].probs[1, 1] == pytest.approx(1.0 / (1.0 + np.exp(2.0)), rel=1e-4)
    assert processor.calls[0]["len"] == 1600
    assert processor.calls[0]["kwargs"] == {
        "sampling_rate": 16000,
        "is_streaming": True,
        "is_first_audio_chunk": True,
    }
    assert all(c["kwargs"]["is_first_audio_chunk"] is False for c in processor.calls[1:])
    assert "is_last_audio_chunk" not in processor.calls[0]["kwargs"]
    assert model.calls[0]["speaker_cache"] is None
    assert model.calls[1]["speaker_cache"] == {"step": 1}
    assert model.calls[2]["speaker_cache"] == {"step": 2}
    assert [c["is_first"] for c in model.calls] == [True, False, False]
    assert all(c["is_streaming"] is True and c["sampling_rate"] == 16000 for c in model.calls)

    r2 = backend.process_chunk(np.zeros(800, dtype=np.float32), 1600)
    assert [r.start_sample for r in r2] == [960, 1280, 1600]
    r3 = backend.process_chunk(np.zeros(500, dtype=np.float32), 2400, is_final=True)
    assert [r.start_sample for r in r3] == [1920, 2240]
    assert [r.is_final for r in r3] == [False, True]
    assert processor.calls[-1]["kwargs"].get("is_last_audio_chunk") is True
    assert processor.calls[-1]["len"] == 660
    assert model.calls[-1]["speaker_cache"] == {"step": len(model.calls) - 1}
    assert backend.flush() == []
    with pytest.raises(RuntimeError):
        backend.process_chunk(np.zeros(160, dtype=np.float32), 2900)


def test_nemotron_probabilities_kept_and_flush_finalizes() -> None:
    processor = FakeNemotronProcessor()
    model = FakeNemotronModel(probs_mode=True)
    backend = NemotronDiarizationBackend(
        model=model, processor=processor, streaming_mode="ultra_low_latency"
    )
    assert backend.streaming_latency_ms == 320.0
    r1 = backend.process_chunk(np.zeros(1600, dtype=np.float32), 0)
    assert r1[0].probs[0, 0] == pytest.approx(0.9)
    assert r1[0].probs[1, 0] == pytest.approx(0.2)

    flushed = backend.flush()
    assert len(flushed) == 1
    assert flushed[0].start_sample == 960
    assert flushed[0].is_final is True
    assert model.calls[-1]["is_last"] is True
    assert backend.flush() == []
    with pytest.raises(RuntimeError):
        backend.process_chunk(np.zeros(160, dtype=np.float32), 1600)


def test_nemotron_flush_single_short_chunk_and_validation() -> None:
    processor = FakeNemotronProcessor()
    model = FakeNemotronModel()
    backend = NemotronDiarizationBackend(model=model, processor=processor)
    # A short stream never reaches the first chunk threshold until flush.
    assert backend.process_chunk(np.zeros(400, dtype=np.float32), 0) == []
    flushed = backend.flush()
    assert len(flushed) == 1
    assert flushed[0].start_sample == 0
    assert flushed[0].is_final is True
    assert model.calls[0]["is_first"] is True
    assert model.calls[0]["is_last"] is True
    assert processor.calls[0]["len"] == 400

    with pytest.raises(ValueError):
        NemotronDiarizationBackend(streaming_mode="fast")
    with pytest.raises(ValueError):
        NemotronDiarizationBackend(frame_ms=0)
    b2 = NemotronDiarizationBackend(model=FakeNemotronModel(), processor=FakeNemotronProcessor())
    with pytest.raises(ValueError):
        b2.process_chunk(np.zeros(0, dtype=np.float32), 0)
    with pytest.raises(ValueError):
        b2.process_chunk(np.zeros((2, 2), dtype=np.float32), 0)
    with pytest.raises(ValueError):
        b2.process_chunk(np.array([np.nan] * 160, dtype=np.float32), 0)
    with pytest.raises(ValueError):
        b2.process_chunk(np.zeros(160, dtype=np.float32), 100)


@pytest.mark.skipif(
    importlib.util.find_spec("transformers") is not None
    and importlib.util.find_spec("torch") is not None,
    reason="transformers/torch installed",
)
def test_nemotron_missing_dependency_is_unavailable() -> None:
    backend = NemotronDiarizationBackend()
    with pytest.raises(BackendUnavailableError):
        backend.process_chunk(np.zeros(160, dtype=np.float32), 0)


# ---------------------------------------------------------------------------
# WeSep TSE / MossFormer2 BSS / ONNX voiceprint
# ---------------------------------------------------------------------------
def test_wesep_adapter_contract() -> None:
    audio = np.linspace(-0.1, 0.1, 1600, dtype=np.float32)
    cue = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    seen = {}

    def runner(a, c):
        seen["audio"] = a.copy()
        seen["cue"] = c.copy()
        return a * 0.5

    backend = WesepOnlineBsrnnBackend(runner=runner)
    out = backend.extract(audio, cue)
    assert out.shape == audio.shape
    np.testing.assert_allclose(out, audio * 0.5)
    np.testing.assert_array_equal(seen["audio"], audio)
    np.testing.assert_array_equal(seen["cue"], cue)
    audio[0] = 9.0  # runner received a copy
    assert seen["audio"][0] != 9.0

    with pytest.raises(BackendUnavailableError):
        WesepOnlineBsrnnBackend().extract(audio, cue)
    with pytest.raises(ValueError):
        backend.extract(np.zeros(0, dtype=np.float32), cue)
    with pytest.raises(ValueError):
        backend.extract(np.zeros((2, 2), dtype=np.float32), cue)
    with pytest.raises(ValueError):
        backend.extract(np.array([np.nan] * 10, dtype=np.float32), cue)
    with pytest.raises(ValueError):
        backend.extract(audio, np.zeros(0, dtype=np.float32))
    with pytest.raises(ValueError):
        backend.extract(audio, np.zeros(4, dtype=np.float32))
    with pytest.raises(ValueError):
        backend.extract(audio, np.array([np.inf, 1.0], dtype=np.float32))
    with pytest.raises(ValueError):
        backend.extract(audio, cue, sample_rate=8000)
    with pytest.raises(ValueError):
        WesepOnlineBsrnnBackend(runner=lambda a, c: a[:-1]).extract(audio, cue)
    with pytest.raises(ValueError):
        WesepOnlineBsrnnBackend(runner=lambda a, c: a * np.nan).extract(audio, cue)


def test_mossformer2_adapter_contract() -> None:
    audio = np.linspace(-0.1, 0.1, 800, dtype=np.float32)
    src_a = np.ones(800, dtype=np.float32) * 0.1
    src_b = np.ones(800, dtype=np.float32) * 0.2
    backend = MossFormer2BssBackend(runner=lambda a: [a, BssSource(src_b, confidence=0.5)])
    sources = backend.separate(audio, max_sources=2)
    assert len(sources) == 2
    np.testing.assert_array_equal(sources[0].audio, audio)
    assert sources[0].confidence == 1.0
    np.testing.assert_array_equal(sources[1].audio, src_b)
    assert sources[1].confidence == 0.5

    assert len(backend.separate(audio, max_sources=1)) == 1
    single = MossFormer2BssBackend(runner=lambda a: src_a)
    assert len(single.separate(audio)) == 1
    wrapped = MossFormer2BssBackend(runner=lambda a: BssSource(src_a, 0.7))
    out = wrapped.separate(audio)
    assert len(out) == 1 and out[0].confidence == 0.7

    with pytest.raises(BackendUnavailableError):
        MossFormer2BssBackend(model_dir="/nonexistent/mossformer2").separate(audio)
    with pytest.raises(ValueError):
        backend.separate(np.zeros(0, dtype=np.float32))
    with pytest.raises(ValueError):
        backend.separate(np.zeros((2, 2), dtype=np.float32))
    with pytest.raises(ValueError):
        backend.separate(np.array([np.nan] * 10, dtype=np.float32))
    with pytest.raises(ValueError):
        backend.separate(audio, sample_rate=8000)
    with pytest.raises(ValueError):
        backend.separate(audio, max_sources=0)
    with pytest.raises(ValueError):
        MossFormer2BssBackend(runner=lambda a: None).separate(audio)
    with pytest.raises(ValueError):
        MossFormer2BssBackend(runner=lambda a: [np.zeros(0, dtype=np.float32)]).separate(audio)
    with pytest.raises(ValueError):
        MossFormer2BssBackend(runner=lambda a: [np.zeros((2, 2), dtype=np.float32)]).separate(audio)
    with pytest.raises(ValueError):
        MossFormer2BssBackend(
            runner=lambda a: [np.array([np.inf] * 800, dtype=np.float32)]
        ).separate(audio)


class FakeOnnxSession:
    def __init__(self, outputs, input_name="feat") -> None:
        self.outputs = outputs
        self.input_name = input_name
        self.runs = []
        self.input_calls = 0

    def get_inputs(self):
        self.input_calls += 1
        return [SimpleNamespace(name=self.input_name)]

    def run(self, output_names, feeds):
        self.runs.append((output_names, dict(feeds)))
        return self.outputs


def test_onnx_voiceprint_adapter_contract() -> None:
    audio = np.linspace(-0.1, 0.1, 800, dtype=np.float32)
    session = FakeOnnxSession([np.array([[3.0, 4.0]], dtype=np.float64)])
    feats_seen = {}

    def feature_fn(audio_in, sample_rate):
        feats_seen["audio"] = audio_in.copy()
        feats_seen["sr"] = sample_rate
        return np.ones((1, 4), dtype=np.float64)

    backend = OnnxVoiceprintBackend(session=session, feature_fn=feature_fn)
    emb = backend.extract(audio, 16000)
    np.testing.assert_allclose(emb, np.array([3.0, 4.0], dtype=np.float32))
    assert feats_seen["sr"] == 16000
    np.testing.assert_array_equal(feats_seen["audio"], audio)
    assert session.input_calls == 1
    _, feeds = session.runs[0]
    assert feeds["feat"].dtype == np.float32
    np.testing.assert_array_equal(feeds["feat"], np.ones((1, 4), dtype=np.float32))

    custom = FakeOnnxSession([np.array([1.0])], input_name="ignored")
    b2 = OnnxVoiceprintBackend(session=custom, feature_fn=feature_fn, input_name="mel")
    assert b2.extract(audio).shape == (1,)
    assert custom.input_calls == 0
    assert "mel" in custom.runs[0][1]

    with pytest.raises(BackendUnavailableError):
        OnnxVoiceprintBackend(session=session).extract(audio)
    with pytest.raises(BackendUnavailableError):
        OnnxVoiceprintBackend(
            model_path="/nonexistent/campplus.onnx", feature_fn=feature_fn
        ).extract(audio)
    with pytest.raises(ValueError):
        backend.extract(np.zeros(0, dtype=np.float32))
    with pytest.raises(ValueError):
        backend.extract(np.zeros((2, 2), dtype=np.float32))
    with pytest.raises(ValueError):
        backend.extract(np.array([np.nan] * 10, dtype=np.float32))
    with pytest.raises(ValueError):
        backend.extract(audio, sample_rate=8000)
    with pytest.raises(ValueError):
        OnnxVoiceprintBackend(
            session=FakeOnnxSession([np.array([1.0])]),
            feature_fn=lambda a, sr: np.array(1.0),
        ).extract(audio)
    with pytest.raises(ValueError):
        OnnxVoiceprintBackend(
            session=FakeOnnxSession([]), feature_fn=feature_fn
        ).extract(audio)
    with pytest.raises(ValueError):
        OnnxVoiceprintBackend(
            session=FakeOnnxSession([np.zeros((0, 2), dtype=np.float32)]),
            feature_fn=feature_fn,
        ).extract(audio)
    with pytest.raises(ValueError):
        OnnxVoiceprintBackend(
            session=FakeOnnxSession([np.array([np.nan], dtype=np.float32)]),
            feature_fn=feature_fn,
        ).extract(audio)
    no_inputs = FakeOnnxSession([np.array([1.0])])
    no_inputs.get_inputs = lambda: []
    with pytest.raises(BackendUnavailableError):
        OnnxVoiceprintBackend(session=no_inputs, feature_fn=feature_fn).extract(audio)
