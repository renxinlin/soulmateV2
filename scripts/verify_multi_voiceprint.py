#!/usr/bin/env python3
"""Verify multi-voiceprint enrollment and multi-reference TSE matching.

The script has two layers:

* deterministic contract checks (voiceprint store, registry multi-template
  identify/cue/persistence, WeSep runner multi-reference matching with a fake
  session, and engine overlap TSE routing with simulated backends);
* a project-local CPU smoke check using real CAM++ / WeSep ONNX weights on
  ``models/samples`` (two templates for speaker 1 + one for speaker 2).

The real check runs on CPU with the bundled sample corpus only; it does NOT
replace GPU / real-device release gates or multi-speaker microphone
calibration.  Results are written to
``artifacts/multi_voiceprint_verification.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rvi import EngineConfig, VoiceprintRegistry  # noqa: E402
from rvi.backends.aec import LoopbackAec  # noqa: E402
from rvi.backends.base import BackendUnavailableError  # noqa: E402
from rvi.backends.sim import (  # noqa: E402
    ScriptedAsrBackend,
    ScriptedDiarizationBackend,
    SpectralBssBackend,
    SpectralTseBackend,
    SpectralVoiceprintBackend,
    place_voice,
    synth_voice,
)
from rvi.backends.vad import EnergyVadBackend  # noqa: E402
from rvi.backends.wesep_tse import (  # noqa: E402
    WesepOnnxRunner,
    WesepOnlineBsrnnBackend,
)
from rvi.core.engine import VoiceInputEngine  # noqa: E402
from rvi.models import model_available, models_root  # noqa: E402
from rvi.voiceprint_store import (  # noqa: E402
    legacy_reference_path,
    load_wav,
    reference_path,
    resolve_reference_paths,
    write_reference_wav,
)

DEFAULT_OUTPUT = (
    ROOT / "artifacts" / "multi_voiceprint_verification.json"
)
SR = 16000
OFFLINE_ENV = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "HUGGINGFACE_HUB_OFFLINE": "1",
    "TOKENIZERS_PARALLELISM": "false",
}


def _cosine(a: Any, b: Any) -> float:
    aa = np.asarray(a, dtype=np.float64).reshape(-1)
    bb = np.asarray(b, dtype=np.float64).reshape(-1)
    denom = float(np.linalg.norm(aa) * np.linalg.norm(bb))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(aa, bb) / denom)


def _sisdr(estimate: Any, reference: Any) -> float:
    est = np.asarray(estimate, dtype=np.float64).reshape(-1)
    ref = np.asarray(reference, dtype=np.float64).reshape(-1)
    energy = float(np.dot(ref, ref))
    if energy <= 1e-12:
        return 0.0
    alpha = float(np.dot(est, ref) / energy)
    projection = alpha * ref
    noise = est - projection
    num = max(float(np.dot(projection, projection)), 1e-12)
    den = max(float(np.dot(noise, noise)), 1e-12)
    return float(10.0 * np.log10(num / den))


def _unit(vec: Any) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    return arr / float(np.linalg.norm(arr))


def _sample(name: str) -> np.ndarray:
    path = models_root() / "samples" / name
    if not path.is_file():
        raise FileNotFoundError(f"missing sample audio: {path}")
    return load_wav(path, SR)


# ---------------------------------------------------------------------------
# Deterministic contract checks
# ---------------------------------------------------------------------------
def check_store_contract() -> Tuple[Dict[str, Any], str]:
    import stat

    with tempfile.TemporaryDirectory() as tmp:
        ref_dir = Path(tmp) / "voiceprint_refs"
        alice_0 = reference_path(ref_dir, "alice/1", 0)
        alice_1 = reference_path(ref_dir, "alice/1", 1)
        other_0 = reference_path(ref_dir, "alice_1", 0)
        assert alice_0 != other_0, "sanitized speaker names collided"

        audio = synth_voice("alice", 400, SR)
        write_reference_wav(alice_0, audio, SR)
        assert stat.S_IMODE(os.stat(alice_0).st_mode) == 0o600
        assert stat.S_IMODE(os.stat(ref_dir).st_mode) == 0o700
        loaded = load_wav(alice_0, SR)
        np.testing.assert_allclose(loaded, audio, atol=1e-6)

        # Legacy single-file layout remains readable for template 0.
        legacy_dir = Path(tmp) / "legacy_refs"
        legacy_dir.mkdir()
        legacy = legacy_reference_path(legacy_dir, "bob")
        legacy.write_bytes(b"legacy")
        resolved = resolve_reference_paths(legacy_dir, "bob", 2)
        assert resolved == [legacy, None]

        write_reference_wav(alice_1, audio, SR)
        resolved_multi = resolve_reference_paths(ref_dir, "alice/1", 3)
        assert resolved_multi == [alice_0, alice_1, None]
        metrics = {
            "numbered_reference": alice_0.name,
            "template_count_resolved": 2,
            "legacy_fallback_index0": True,
            "file_mode": "0600",
            "dir_mode": "0700",
        }
    return metrics, "参考音频编号存储、legacy 回退、0600 权限与 16 kHz 读写契约通过"


def check_registry_contract() -> Tuple[Dict[str, Any], str]:
    class FixedBackend:
        def __init__(self, vectors) -> None:
            self.vectors = [
                np.asarray(v, dtype=np.float32) for v in vectors
            ]

        def extract(self, audio, sample_rate=16000):
            return self.vectors.pop(0)

    backend = FixedBackend([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    registry = VoiceprintRegistry(backend=backend)
    audio = synth_voice("alice", 2000, SR)
    registry.enroll("alice", audio)
    profile = registry.enroll("alice", audio)
    registry.enroll("bob", audio)
    assert profile.count == 2 and len(profile.embeddings) == 2
    assert _cosine(profile.embedding, [1, 1, 0]) > 0.999

    hit = registry.identify([0, 1, 0])
    assert hit.matched and hit.speaker_id == "alice" and hit.score > 0.999
    bob_hit = registry.identify([0, 0, 1])
    assert bob_hit.matched and bob_hit.speaker_id == "bob"

    cue_best = registry.cue_for("alice", _unit([0.15, 0.99, 0.0]))
    cue_other = registry.cue_for("alice", _unit([0.99, 0.15, 0.0]))
    cue_default = registry.cue_for("alice")
    assert _cosine(cue_best, [0, 1, 0]) > 0.999
    assert _cosine(cue_other, [1, 0, 0]) > 0.999
    assert _cosine(cue_default, [1, 0, 0]) > 0.999
    assert registry.cue_for("nobody") is None

    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "voiceprints.json"
        registry.save(str(target))
        payload = json.loads(target.read_text(encoding="utf-8"))
        assert payload["version"] == 2
        alice_payload = next(
            item for item in payload["profiles"] if item["speaker_id"] == "alice"
        )
        assert len(alice_payload["embeddings"]) == 2
        restored = VoiceprintRegistry.from_file(str(target))
        assert len(restored.get("alice").embeddings) == 2
        assert restored.identify([0, 1, 0]).speaker_id == "alice"
        assert restored.cue_for("alice", _unit([0, 1, 0])) is not None

        legacy_path = Path(tmp) / "legacy.json"
        legacy_path.write_text(
            json.dumps(
                {
                    "version": 1,
                    "sample_rate": 16000,
                    "profiles": [
                        {
                            "speaker_id": "legacy",
                            "embedding": [1, 0, 0],
                            "count": 1,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        legacy = VoiceprintRegistry()
        legacy.load(str(legacy_path))
        assert len(legacy.get("legacy").embeddings) == 1
        assert legacy.identify([1, 0, 0]).speaker_id == "legacy"

    metrics = {
        "registry_version": payload["version"],
        "speaker_count": 2,
        "alice_templates": 2,
        "identify_best_template_score": round(float(hit.score), 4),
        "cue_selection_matches_query": True,
        "legacy_v1_compatible": True,
    }
    return metrics, "注册库多模板识别/最佳模板 cue/JSON v2 持久化与 v1 兼容契约通过"


def check_tse_runner_contract() -> Tuple[Dict[str, Any], str]:
    class FakeSession:
        def __init__(self) -> None:
            self.runs: List[Dict[str, Any]] = []

        def get_inputs(self):
            return [
                SimpleNamespace(name="mixture"),
                SimpleNamespace(name="reference"),
            ]

        def run(self, _outputs, feeds):
            self.runs.append(feeds)
            return [feeds["mixture"].reshape(-1) * 0.5]

    session = FakeSession()
    runner = WesepOnnxRunner(model_path="/unused.onnx", session=session)
    assert runner.min_similarity == 0.50
    ref_alice_a = np.ones(48000, dtype=np.float32) * 0.1
    ref_alice_b = np.ones(48000, dtype=np.float32) * 0.2
    ref_bob = np.ones(48000, dtype=np.float32) * 0.3
    runner.register_reference(
        ref_alice_a, speaker_id="alice", embedding=[1, 0, 0]
    )
    runner.register_reference(
        ref_alice_b, speaker_id="alice", embedding=[0, 1, 0]
    )
    runner.register_reference(ref_bob, speaker_id="bob", embedding=[0, 0, 1])
    assert runner.reference_count == 3
    assert runner.reference_speakers() == ["alice", "bob"]

    sid, score = runner.match_reference(
        np.array([0.05, 0.99, 0.1], dtype=np.float32)
    )
    assert sid == "alice" and score > 0.98
    sid_b, score_b = runner.match_reference(
        np.array([0.0, 0.05, 0.99], dtype=np.float32)
    )
    assert sid_b == "bob" and score_b > 0.98

    mix = np.ones(1600, dtype=np.float32) * 0.4
    runner(mix, np.array([0.1, 0.1, 0.99], dtype=np.float32))
    assert abs(float(session.runs[-1]["reference"][0, 0]) - 0.3) < 1e-5
    runner(mix, np.array([0.99, 0.05, 0.05], dtype=np.float32))
    assert abs(float(session.runs[-1]["reference"][0, 0]) - 0.1) < 1e-5

    rejected = False
    try:
        runner.match_reference(np.array([-1.0, -1.0, 0.0], dtype=np.float32))
    except BackendUnavailableError:
        rejected = True
    assert rejected, "below-threshold cue should be rejected"

    mismatch = False
    try:
        runner.match_reference(np.array([1.0, 0.0], dtype=np.float32))
    except ValueError:
        mismatch = True
    assert mismatch, "dimension mismatch should raise ValueError"

    runner.clear_references()
    assert runner.reference_count == 0 and runner.reference_speakers() == []

    backend = WesepOnlineBsrnnBackend(model_path="/unused.onnx")
    backend.register_reference(ref_alice_a, speaker_id="alice", embedding=[1, 0])
    backend.register_reference(ref_alice_b, speaker_id="alice", embedding=[0, 1])
    assert backend.reference_count == 2
    assert backend.match_reference(np.array([0.0, 1.0], dtype=np.float32))[0] == "alice"
    backend.clear_references()
    forwarded = backend.reference_count == 0 and backend.reference_speakers() == []

    metrics = {
        "min_cue_similarity": runner.min_similarity,
        "references_registered": 3,
        "best_speaker_alice": sid,
        "best_score_alice": round(score, 4),
        "best_speaker_bob": sid_b,
        "selected_reference_waveform_by_cue": True,
        "below_threshold_rejected": rejected,
        "dimension_mismatch_rejected": mismatch,
        "backend_forwarding_cleared": forwarded,
    }
    return metrics, (
        "WeSep runner 多参考注册/按 cue 选参考/阈值拒绝/维度校验与后端转发契约通过"
    )


class _RecordingTse:
    def __init__(self) -> None:
        self.inner = SpectralTseBackend()
        self.cues: List[np.ndarray] = []
        self.calls = 0

    def extract(self, audio, cue, sample_rate=16000):
        self.calls += 1
        self.cues.append(np.asarray(cue, dtype=np.float32).copy())
        return self.inner.extract(audio, cue, sample_rate)


def _process_audio(engine: VoiceInputEngine, mic: np.ndarray):
    events: List[Any] = []
    for start in range(0, mic.size, 320):
        events.extend(engine.process_chunk(mic[start : start + 320]))
    events.extend(engine.wait_async(5.0))
    events.extend(engine.close())
    return events


def check_engine_contract() -> Tuple[Dict[str, Any], str]:
    ms = lambda value: int(round(value * SR / 1000.0))
    mic = np.zeros(ms(3000), dtype=np.float32)
    place_voice(mic, "bob", 200, 1800)
    place_voice(mic, "alice", 800, 1600)
    diar_script = [
        (200, 800, 0),
        (800, 1600, 0),
        (800, 1600, 1),
        (1600, 1900, 0),
    ]
    asr_script = [(None, 0, 2400, "小伴，帮我查一下天气")]
    cfg = EngineConfig()
    voiceprint = SpectralVoiceprintBackend()
    registry = VoiceprintRegistry(
        backend=voiceprint,
        sample_rate=cfg.sample_rate,
        min_enroll_ms=cfg.voiceprint_min_enroll_ms,
        min_rms=cfg.voiceprint_min_rms,
        min_score=cfg.identity_min_score,
        min_margin=cfg.identity_min_margin,
    )
    registry.enroll("alice", synth_voice("alice", 2000, SR))
    updated = registry.enroll("alice", synth_voice("bob", 2000, SR))
    assert updated.count == 2 and len(updated.embeddings) == 2
    recording = _RecordingTse()
    engine = VoiceInputEngine(
        cfg,
        aec=LoopbackAec(),
        vad=EnergyVadBackend(),
        diarization=ScriptedDiarizationBackend(diar_script),
        asr=ScriptedAsrBackend(asr_script),
        voiceprint=voiceprint,
        tse=recording,
        bss=SpectralBssBackend(),
        registry=registry,
    )
    events = _process_audio(engine, mic)
    finals = [e for e in events if getattr(e, "type", None) == "turn.final"]
    assert len(finals) == 1
    final = finals[0]
    assert final.speaker_id == "alice"
    assert final.source == "tse"
    assert final.route_reason == "overlap_tse_registry"
    assert recording.calls == 1
    cue = recording.cues[0]
    bob_vec = voiceprint.extract(synth_voice("bob", 1000, SR))
    alice_vec = voiceprint.extract(synth_voice("alice", 1000, SR))
    bob_sim = float(np.dot(cue, bob_vec))
    alice_sim = float(np.dot(cue, alice_vec))
    assert bob_sim > 0.99 and alice_sim < 0.5

    metrics = {
        "overlap_route_reason": final.route_reason,
        "source": final.source,
        "final_speaker_id": final.speaker_id,
        "revision": final.revision,
        "degraded": bool(final.degraded),
        "uncovered_speakers": list(final.uncovered_speakers),
        "segments": [
            {
                "speaker_id": seg.speaker_id,
                "source": seg.source,
                "route_reason": seg.route_reason,
            }
            for seg in final.segments
        ],
        "tse_calls": recording.calls,
        "cue_vs_selected_template_cosine": round(bob_sim, 4),
        "cue_vs_other_template_cosine": round(alice_sim, 4),
    }
    return metrics, (
        "引擎重叠场景从多模板说话人选择最佳模板作为 TSE cue 并完成路由契约通过"
    )


# ---------------------------------------------------------------------------
# Project-local real CPU smoke
# ---------------------------------------------------------------------------
def check_real_local_cpu() -> Tuple[Dict[str, Any], str]:
    from rvi.backends.voiceprint_onnx import OnnxVoiceprintBackend

    for key, value in OFFLINE_ENV.items():
        os.environ.setdefault(key, value)
    if not model_available("voiceprint"):
        raise RuntimeError(
            "project-local voiceprint model is missing; run download_models.py "
            "or pass --skip-real"
        )

    started = time.time()
    cfg = EngineConfig()
    s1a = _sample("speaker1_a_cn_16k.wav")
    s1b = _sample("speaker1_b_cn_16k.wav")
    s2a = _sample("speaker2_a_cn_16k.wav")

    voiceprint = OnnxVoiceprintBackend()
    e1a = voiceprint.extract(s1a, SR)
    e1b = voiceprint.extract(s1b, SR)
    e2a = voiceprint.extract(s2a, SR)
    same_cos = _cosine(e1a, e1b)
    diff_cos = max(_cosine(e1a, e2a), _cosine(e1b, e2a))
    assert same_cos > 0.30 and same_cos - diff_cos > 0.20

    registry = VoiceprintRegistry(
        backend=voiceprint,
        sample_rate=SR,
        min_enroll_ms=cfg.voiceprint_min_enroll_ms,
        min_rms=cfg.voiceprint_min_rms,
        min_score=0.50,
        min_margin=0.05,
    )
    registry.enroll("spk1", s1a)
    cross_ident = registry.identify(e1b)
    assert cross_ident.matched and cross_ident.speaker_id == "spk1", (
        "single-template cross-utterance identification failed"
    )
    profile = registry.enroll("spk1", s1b)
    assert profile.count == 2 and len(profile.embeddings) == 2
    registry.enroll("spk2", s2a)
    exact_ident = registry.identify(e1b)
    assert exact_ident.speaker_id == "spk1" and exact_ident.score > 0.999
    spk2_ident = registry.identify(e2a)
    assert spk2_ident.speaker_id == "spk2" and spk2_ident.score > 0.999

    cue = registry.cue_for("spk1", e1b)
    assert cue is not None
    template_scores = [
        _cosine(cue, template) for template in profile.embeddings
    ]
    best_index = int(np.argmax(template_scores))
    assert best_index == 1, "cue_for did not select the best matching template"

    with tempfile.TemporaryDirectory() as tmp:
        registry_path = Path(tmp) / "voiceprints.json"
        reference_dir = Path(tmp) / "voiceprint_refs"
        registry.save(str(registry_path))
        template_audios = {
            ("spk1", 0): s1a,
            ("spk1", 1): s1b,
            ("spk2", 0): s2a,
        }
        for (speaker_id, index), audio in template_audios.items():
            write_reference_wav(
                reference_path(reference_dir, speaker_id, index), audio, SR
            )
        payload = json.loads(registry_path.read_text(encoding="utf-8"))
        assert payload["version"] == 2

        restored = VoiceprintRegistry()
        restored.load(str(registry_path))
        backend = WesepOnlineBsrnnBackend(
            voiceprint=voiceprint,
            min_cue_similarity=cfg.tse_min_cue_similarity,
        )
        for item in restored.list():
            templates = item.embeddings or (item.embedding,)
            paths = resolve_reference_paths(
                reference_dir, item.speaker_id, len(templates)
            )
            assert all(path is not None for path in paths)
            for template, path in zip(templates, paths):
                assert path is not None
                backend.register_reference(
                    load_wav(path, SR),
                    speaker_id=item.speaker_id,
                    embedding=template,
                )
        assert backend.reference_count == 3
        assert backend.reference_speakers() == ["spk1", "spk2"]
        sid, score = backend.match_reference(restored.cue_for("spk1", e1b))
        assert sid == "spk1" and score > 0.999
        sid2, score2 = backend.match_reference(restored.cue_for("spk2", e2a))
        assert sid2 == "spk2" and score2 > 0.999

        # Cross-utterance query accepted by the relaxed default threshold, and
        # a different speaker's cue still rejected when only spk1 is registered.
        single = WesepOnlineBsrnnBackend(voiceprint=voiceprint)
        single.register_reference(s1a, speaker_id="spk1", embedding=e1a)
        cross_sid, cross_score = single.match_reference(e1b)
        assert cross_sid == "spk1" and cross_score > 0.5
        mismatch_rejected = False
        try:
            single.match_reference(e2a)
        except BackendUnavailableError:
            mismatch_rejected = True
        assert mismatch_rejected

        n = min(s1a.size, s2a.size)
        mix = (s1a[:n] + s2a[:n]).astype(np.float32)
        tse_started = time.time()
        extracted = backend.extract(
            mix, restored.cue_for("spk1", e1b), SR
        )
        tse_elapsed = time.time() - tse_started
        raw_si_sdr = _sisdr(mix, s1a[:n])
        out_si_sdr = _sisdr(extracted, s1a[:n])
        improvement = out_si_sdr - raw_si_sdr
        assert extracted.shape == mix.shape and np.all(np.isfinite(extracted))
        assert improvement > 5.0, f"TSE improvement too low: {improvement:.2f} dB"

    metrics = {
        "embedding_dim": int(e1a.shape[0]),
        "same_speaker_cosine": round(same_cos, 4),
        "different_speaker_cosine": round(diff_cos, 4),
        "single_template_cross_identify": {
            "speaker_id": cross_ident.speaker_id,
            "score": round(float(cross_ident.score), 4),
        },
        "multi_template_exact_identify": {
            "speaker_id": exact_ident.speaker_id,
            "score": round(float(exact_ident.score), 4),
        },
        "multi_template_cue_selected_index": best_index,
        "reference_count": 3,
        "reference_speakers": ["spk1", "spk2"],
        "cross_utterance_match": {
            "speaker_id": cross_sid,
            "score": round(float(cross_score), 4),
        },
        "cross_speaker_cue_rejected": mismatch_rejected,
        "tse_input_seconds": round(n / SR, 2),
        "raw_mixture_si_sdr_db": round(raw_si_sdr, 2),
        "tse_output_si_sdr_db": round(out_si_sdr, 2),
        "si_sdr_improvement_db": round(improvement, 2),
        "tse_inference_seconds": round(tse_elapsed, 2),
        "elapsed_s": round(time.time() - started, 2),
    }
    return metrics, (
        f"本地真实 CAM++/WeSep CPU 多声纹 smoke：spk1 两模板 + spk2 一模板，"
        f"原始/跨音频 cosine={same_cos:.3f}/{diff_cos:.3f}，"
        f"多参考 TSE SI-SDR +{improvement:.2f}dB，未注册 cue 拒绝"
    )


def _run_check(
    name: str, fn: Callable[[], Tuple[Dict[str, Any], str]]
) -> Dict[str, Any]:
    started = time.time()
    try:
        metrics, summary = fn()
        return {
            "status": "passed",
            "elapsed_s": round(time.time() - started, 3),
            "metrics": metrics,
            "summary": summary,
        }
    except Exception as exc:
        return {
            "status": "failed",
            "elapsed_s": round(time.time() - started, 3),
            "error": f"{type(exc).__name__}: {exc}",
        }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--skip-real",
        action="store_true",
        help="skip the project-local CPU CAM++/WeSep smoke check",
    )
    args = parser.parse_args(argv)

    checks: Dict[str, Dict[str, Any]] = {}
    checks["store_contract"] = _run_check("store_contract", check_store_contract)
    checks["registry_contract"] = _run_check(
        "registry_contract", check_registry_contract
    )
    checks["tse_runner_contract"] = _run_check(
        "tse_runner_contract", check_tse_runner_contract
    )
    checks["engine_contract"] = _run_check(
        "engine_contract", check_engine_contract
    )
    if args.skip_real:
        checks["real_local_cpu"] = {
            "status": "skipped",
            "elapsed_s": 0.0,
            "summary": "已通过 --skip-real 跳过本地真实模型 CPU smoke",
        }
    else:
        checks["real_local_cpu"] = _run_check(
            "real_local_cpu", check_real_local_cpu
        )

    failed = [
        name for name, item in checks.items() if item.get("status") == "failed"
    ]
    passed = bool(checks) and not failed
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "verification_scope": (
            "多声纹注册与 TSE 多参考匹配验证：存储/注册库/runner/引擎契约（确定性仿真）"
            "+ 项目本地真实 CAM++/WeSep ONNX CPU smoke（models/samples 语料）；"
            "不代表 GPU/真机时延、真实多说话人麦克风场景或发布门禁验收"
        ),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
        },
        "checks": checks,
        "passed": passed,
        "skipped_checks": [
            name for name, item in checks.items()
            if item.get("status") == "skipped"
        ],
        "boundary": (
            "真实模型检查仅覆盖项目本地样本语料的 CPU 冒烟；"
            "身份阈值与 TSE 参考阈值仍需在目标设备真实音频上校准，"
            "GPU/真机发布门禁仍为 pending"
        ),
    }
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")

    for name, item in checks.items():
        detail = item.get("summary") or item.get("error", "")
        print(f"[{item['status']}] {name}: {detail}")
    ok = sum(1 for item in checks.values() if item.get("status") == "passed")
    print(f"[总结] {ok}/{len(checks)} 项通过；结果已写入 {output}")
    print(
        "[边界] 真实模型仅 CPU 样本语料 smoke；阈值校准与 GPU/真机门禁仍 pending。"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
