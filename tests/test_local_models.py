"""Tests for project-local model resolution and offline default loading."""

from __future__ import annotations

import importlib.util
import io
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rvi import models
from rvi.backends.base import BackendUnavailableError
from rvi.backends.mossformer2_bss import MossFormer2BssBackend
from rvi.backends.mossformer2_runner import MossFormer2LocalRunner
from rvi.backends.nemotron_diarization import NemotronDiarizationBackend
from rvi.backends.sensevoice import SenseVoiceAsrBackend
from rvi.backends.funasr_vad import FsmnVadBackend
from rvi.backends.voiceprint_onnx import OnnxVoiceprintBackend
from rvi.backends.wesep_tse import WesepOnnxRunner, WesepOnlineBsrnnBackend


def test_models_root_default_and_env_override(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv("RVI_MODELS_DIR", raising=False)
    assert models.models_root() == models.project_root() / "models"
    override = tmp_path / "weights"
    monkeypatch.setenv("RVI_MODELS_DIR", str(override))
    assert models.models_root() == override.resolve()
    assert models.model_dir("vad") == override.resolve() / "vad" / "fsmn-vad"
    assert models.model_file("voiceprint", "x.onnx") == (
        override.resolve()
        / "voiceprint"
        / "campplus"
        / "x.onnx"
    )


def test_require_model_dir_reports_missing_and_accepts_complete(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setenv("RVI_MODELS_DIR", str(tmp_path))
    assert models.model_available("vad") is False
    missing = models.missing_model_files("vad")
    assert "model.pt" in missing and "config.yaml" in missing
    with pytest.raises(FileNotFoundError) as excinfo:
        models.require_model_dir("vad")
    assert "download_models.py" in str(excinfo.value)

    directory = models.model_dir("vad")
    directory.mkdir(parents=True)
    for name in models.REQUIRED_FILES["vad"]:
        (directory / name).write_bytes(b"x")
    assert models.model_available("vad") is True
    assert models.require_model_dir("vad") == directory
    assert models.local_model_path("vad") == str(directory)


def test_unknown_model_kind_rejected() -> None:
    with pytest.raises(ValueError):
        models.model_dir("no-such-model")


def test_backends_fail_closed_when_project_models_missing(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setenv("RVI_MODELS_DIR", str(tmp_path))
    audio = np.ones(1600, dtype=np.float32) * 0.1

    with pytest.raises(BackendUnavailableError):
        OnnxVoiceprintBackend().extract(audio)

    with pytest.raises(BackendUnavailableError):
        MossFormer2BssBackend().separate(audio)

    with pytest.raises(BackendUnavailableError):
        MossFormer2LocalRunner()

    with pytest.raises(BackendUnavailableError):
        WesepOnnxRunner()

    tse = WesepOnlineBsrnnBackend()
    with pytest.raises(BackendUnavailableError):
        tse.extract(audio, np.ones(8, dtype=np.float32))

    asr = SenseVoiceAsrBackend()
    with pytest.raises(BackendUnavailableError):
        asr.transcribe(audio, 0, audio.size, 16000)

    diar = NemotronDiarizationBackend()
    with pytest.raises(BackendUnavailableError):
        diar.process_chunk(audio, 0, is_final=True)

    vad = FsmnVadBackend()
    with pytest.raises(BackendUnavailableError):
        for offset in range(0, 20 * 160, 160):
            vad.process_frame(audio[:160], offset, offset + 160, False)


def test_wesep_onnx_runner_reference_bank_and_mismatch() -> None:
    class FakeSession:
        def __init__(self) -> None:
            self.runs = []

        def get_inputs(self):
            return [SimpleNamespace(name="mixture"), SimpleNamespace(name="reference")]

        def run(self, _outputs, feeds):
            self.runs.append(feeds)
            return [feeds["mixture"].reshape(-1) * 0.5]

    session = FakeSession()
    runner = WesepOnnxRunner(model_path="/unused.onnx", session=session)
    reference = np.ones(48000, dtype=np.float32) * 0.1
    cue = runner.register_reference(
        reference, speaker_id="spk1", embedding=np.array([1.0, 0.0], dtype=np.float32)
    )
    np.testing.assert_allclose(cue, np.array([1.0, 0.0], dtype=np.float32))
    mix = np.ones(1600, dtype=np.float32) * 0.2
    out = runner(mix, cue)
    np.testing.assert_allclose(out, mix * 0.5)
    assert session.runs[0]["mixture"].shape == (1, 1600)
    assert session.runs[0]["reference"].shape == (1, 48000)

    with pytest.raises(BackendUnavailableError):
        runner(mix, np.array([0.0, 1.0], dtype=np.float32))
    with pytest.raises(BackendUnavailableError):
        WesepOnnxRunner(model_path="/unused.onnx", session=FakeSession()).register_reference(
            reference
        )


def test_wesep_runner_multi_voiceprint_reference_matching() -> None:
    class FakeSession:
        def __init__(self) -> None:
            self.runs = []

        def get_inputs(self):
            return [SimpleNamespace(name="mixture"), SimpleNamespace(name="reference")]

        def run(self, _outputs, feeds):
            self.runs.append(feeds)
            return [feeds["mixture"].reshape(-1) * 0.5]

    session = FakeSession()
    runner = WesepOnnxRunner(model_path="/unused.onnx", session=session)
    assert runner.min_similarity == 0.5
    ref_a1 = np.ones(48000, dtype=np.float32) * 0.1
    ref_a2 = np.ones(48000, dtype=np.float32) * 0.2
    ref_b = np.ones(48000, dtype=np.float32) * 0.3
    runner.register_reference(ref_a1, speaker_id="alice", embedding=[1, 0, 0])
    runner.register_reference(ref_a2, speaker_id="alice", embedding=[0, 1, 0])
    runner.register_reference(ref_b, speaker_id="bob", embedding=[0, 0, 1])
    assert runner.reference_count == 3
    assert runner.reference_speakers() == ["alice", "bob"]

    sid, score = runner.match_reference(np.array([0, 0.98, 0.2], dtype=np.float32))
    assert sid == "alice" and score > 0.97
    mix = np.ones(1600, dtype=np.float32) * 0.4
    out = runner(mix, np.array([0.1, 0.1, 0.99], dtype=np.float32))
    np.testing.assert_allclose(out, mix * 0.5)
    assert session.runs[-1]["reference"][0, 0] == pytest.approx(0.3)

    runner(mix, np.array([0.99, 0.1, 0.0], dtype=np.float32))
    assert session.runs[-1]["reference"][0, 0] == pytest.approx(0.1)
    with pytest.raises(BackendUnavailableError):
        runner.match_reference(np.array([-1.0, -1.0, 0.0], dtype=np.float32))
    with pytest.raises(ValueError):
        runner.match_reference(np.array([1.0, 0.0], dtype=np.float32))
    with pytest.raises(ValueError):
        WesepOnnxRunner(model_path="/unused.onnx", session=session, min_similarity=0.0)

    runner.clear_references()
    assert runner.reference_count == 0
    assert runner.reference_speakers() == []
    with pytest.raises(BackendUnavailableError):
        runner(mix, np.array([1.0, 0.0, 0.0], dtype=np.float32))


def test_wesep_backend_multi_reference_forwarding() -> None:
    backend = WesepOnlineBsrnnBackend(model_path="/unused.onnx")
    reference = np.ones(48000, dtype=np.float32) * 0.1
    backend.register_reference(reference, speaker_id="alice", embedding=[1, 0])
    backend.register_reference(reference, speaker_id="alice", embedding=[0, 1])
    backend.register_reference(reference, speaker_id="bob", embedding=[0.7, 0.7])
    assert backend.reference_count == 3
    assert backend.reference_speakers() == ["alice", "bob"]
    sid, score = backend.match_reference(np.array([0, 1], dtype=np.float32))
    assert sid == "alice" and score == pytest.approx(1.0)
    backend.clear_references()
    assert backend.reference_count == 0
    custom = WesepOnlineBsrnnBackend(runner=lambda a, c: a)
    assert custom.reference_count == 0
    with pytest.raises(BackendUnavailableError):
        custom.register_reference(reference)


def test_campplus_feature_extractor_shape(monkeypatch, tmp_path) -> None:
    pytest.importorskip("kaldi_native_fbank")
    from rvi.backends.voiceprint_features import campplus_fbank_features

    t = np.arange(32000, dtype=np.float32) / 16000.0
    audio = (0.1 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    first = campplus_fbank_features(audio, 16000)
    second = campplus_fbank_features(audio, 16000)
    assert first.ndim == 3 and first.shape[0] == 1 and first.shape[2] == 80
    assert first.shape[1] > 0
    np.testing.assert_array_equal(first, second)


def test_funasr_backends_disable_pbar_unless_configured(monkeypatch) -> None:
    calls = []

    class FakeAutoModel:
        def __init__(self, **kwargs) -> None:
            calls.append(dict(kwargs))

    monkeypatch.setitem(
        sys.modules, "funasr", SimpleNamespace(AutoModel=FakeAutoModel)
    )

    vad = FsmnVadBackend(model_name="/unused/vad")
    vad._ensure_model()
    asr = SenseVoiceAsrBackend(model_name="/unused/asr")
    asr._ensure_loaded()
    assert calls[0]["disable_pbar"] is True
    assert calls[1]["disable_pbar"] is True

    vad_log = FsmnVadBackend(
        model_name="/unused/vad", rtf_avg_log_enabled=True
    )
    vad_log._ensure_model()
    asr_log = SenseVoiceAsrBackend(
        model_name="/unused/asr", rtf_avg_log_enabled=True
    )
    asr_log._ensure_loaded()
    assert calls[2]["disable_pbar"] is False
    assert calls[3]["disable_pbar"] is False

    from rvi.config import EngineConfig
    from rvi.local_runtime import build_local_backends

    default_backends = build_local_backends()
    assert default_backends.vad.rtf_avg_log_enabled is False
    assert default_backends.asr.rtf_avg_log_enabled is False
    enabled_backends = build_local_backends(
        EngineConfig(rtf_avg_log_enabled=True)
    )
    assert enabled_backends.vad.rtf_avg_log_enabled is True
    assert enabled_backends.asr.rtf_avg_log_enabled is True


def _load_download_models_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "download_models.py"
    spec = importlib.util.spec_from_file_location("download_models", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_release_helpers_parse_checksums_and_safe_extract(tmp_path) -> None:
    script = _load_download_models_script()
    sums = script.parse_sha256sums(
        f"{'a' * 64}  vad.tar.gz\n{'b' * 64} *MANIFEST.json\n"
    )
    assert sums == {"vad.tar.gz": "a" * 64, "MANIFEST.json": "b" * 64}

    src = tmp_path / "src"
    (src / "vad").mkdir(parents=True)
    (src / "vad" / "x.txt").write_text("ok")
    good = tmp_path / "good.tar.gz"
    with tarfile.open(good, "w:gz") as archive:
        archive.add(src / "vad", arcname="vad")
    root = tmp_path / "models"
    root.mkdir()
    script._safe_extract(good, root)
    assert (root / "vad" / "x.txt").read_text() == "ok"

    bad = tmp_path / "bad.tar.gz"
    with tarfile.open(bad, "w:gz") as archive:
        info = tarfile.TarInfo("../escape.txt")
        info.size = 3
        archive.addfile(info, io.BytesIO(b"bad"))
    with pytest.raises(RuntimeError):
        script._safe_extract(bad, root)
