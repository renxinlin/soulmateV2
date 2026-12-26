#!/usr/bin/env python3
"""Verify that every model-backed module loads project-local weights and works.

Each module check runs in its own subprocess (limiting peak memory and
isolating failures) with Hugging Face/Transformers offline flags set.  The
checks use real project-local weights and real inference on CPU; they do NOT
replace GPU / real-device release gates.

Usage::

    python3 scripts/verify_local_models.py                # all checks
    python3 scripts/verify_local_models.py --only bss     # one module
    python3 scripts/verify_local_models.py --only voiceprint,tse

Results are written to ``artifacts/local_models_verification.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

ARTIFACTS = ROOT / "artifacts"
DEFAULT_OUTPUT = ARTIFACTS / "local_models_verification.json"
RESULT_PREFIX = "RVI_RESULT:"
ORDER = ["vad", "asr", "voiceprint", "aec", "tse", "diarization", "bss", "engine"]
TIMEOUTS = {
    "vad": 120,
    "asr": 180,
    "voiceprint": 120,
    "aec": 60,
    "tse": 180,
    "diarization": 240,
    "bss": 300,
    "engine": 360,
}
OFFLINE_ENV = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "HUGGINGFACE_HUB_OFFLINE": "1",
    "TOKENIZERS_PARALLELISM": "false",
}


def _load_sample(name: str) -> Any:
    import numpy as np
    import soundfile as sf  # type: ignore

    path = ROOT / "models" / "samples" / name
    audio, sample_rate = sf.read(str(path), dtype="float32")
    if sample_rate != 16000:
        raise AssertionError(f"sample {name} has unexpected sample rate {sample_rate}")
    return np.asarray(audio, dtype=np.float32)


def _rms_mb() -> float:
    import psutil

    info = psutil.Process().memory_info()
    rss = getattr(info, "peak_wset", info.rss)
    return round(float(rss) / (1024.0 * 1024.0), 1)


def _cosine(a: Any, b: Any) -> float:
    import numpy as np

    aa = np.asarray(a, dtype=np.float64).reshape(-1)
    bb = np.asarray(b, dtype=np.float64).reshape(-1)
    denom = float(np.linalg.norm(aa) * np.linalg.norm(bb))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(aa, bb) / denom)


def _sisdr(estimate: Any, reference: Any) -> float:
    import numpy as np

    est = np.asarray(estimate, dtype=np.float64).reshape(-1)
    ref = np.asarray(reference, dtype=np.float64).reshape(-1)
    if est.size != ref.size or est.size == 0:
        raise ValueError("SI-SDR inputs must be non-empty and equal length")
    energy = float(np.dot(ref, ref))
    if energy <= 1e-12:
        return 0.0
    alpha = float(np.dot(est, ref) / energy)
    projection = alpha * ref
    noise = est - projection
    num = max(float(np.dot(projection, projection)), 1e-12)
    den = max(float(np.dot(noise, noise)), 1e-12)
    return float(10.0 * np.log10(num / den))


# ---------------------------------------------------------------------------
# Module checks
# ---------------------------------------------------------------------------
def check_vad() -> Tuple[Dict[str, Any], str]:
    from rvi.backends.funasr_vad import FsmnVadBackend

    audio = _load_sample("speaker1_a_cn_16k.wav")
    frame_samples = 160  # 10 ms
    total = int(audio.size // frame_samples) * frame_samples
    audio = audio[:total]
    backend = FsmnVadBackend()
    frames = []
    for offset in range(0, total, frame_samples):
        vf = backend.process_frame(
            audio[offset : offset + frame_samples], offset, offset + frame_samples, False
        )
        if vf is not None:
            frames.append(vf)
    frames.extend(backend.flush())
    expected = total // frame_samples
    speech_frames = sum(1 for frame in frames if frame.is_speech)
    ratio = speech_frames / max(len(frames), 1)
    assert len(frames) == expected, f"frame count {len(frames)} != {expected}"
    assert speech_frames >= 50, f"too few speech frames: {speech_frames}"
    assert 0.05 < ratio < 1.0, f"unexpected speech ratio {ratio:.3f}"
    metrics = {
        "audio_seconds": round(float(total) / 16000.0, 2),
        "frames": len(frames),
        "speech_frames": speech_frames,
        "speech_ms": speech_frames * 10,
        "speech_ratio": round(ratio, 3),
    }
    summary = (
        f"FSMN-VAD 本地流式推理 {metrics['audio_seconds']}s 音频，"
        f"检出语音 {metrics['speech_ms']}ms（占比 {metrics['speech_ratio']:.0%}）"
    )
    return metrics, summary


def check_asr() -> Tuple[Dict[str, Any], str]:
    from rvi.backends.sensevoice import SenseVoiceAsrBackend

    backend = SenseVoiceAsrBackend()
    outputs: Dict[str, Any] = {}
    for sample in ("speaker1_a_cn_16k.wav", "speaker2_a_cn_16k.wav"):
        audio = _load_sample(sample)
        result = backend.transcribe(audio, 0, int(audio.size), 16000)
        assert result.text and len(result.text) >= 4, f"empty ASR text for {sample}"
        assert result.language == "zh", f"unexpected language {result.language!r}"
        outputs[sample.split("_")[0]] = {
            "text": result.text,
            "language": result.language,
            "emotion": result.emotion,
            "events": list(result.events),
        }
    assert outputs["speaker1"]["text"] != outputs["speaker2"]["text"]
    metrics = {"utterances": outputs}
    summary = (
        "SenseVoiceSmall 离线转写：" + "；".join(
            f"{key}={value['text']}" for key, value in outputs.items()
        )
    )
    return metrics, summary


def check_voiceprint() -> Tuple[Dict[str, Any], str]:
    from rvi.backends.voiceprint_onnx import OnnxVoiceprintBackend
    from rvi.core.registry import VoiceprintRegistry

    backend = OnnxVoiceprintBackend()
    s1a = _load_sample("speaker1_a_cn_16k.wav")
    s1b = _load_sample("speaker1_b_cn_16k.wav")
    s2a = _load_sample("speaker2_a_cn_16k.wav")
    e1a = backend.extract(s1a, 16000)
    e1b = backend.extract(s1b, 16000)
    e2a = backend.extract(s2a, 16000)
    e1a_again = backend.extract(s1a, 16000)
    same = _cosine(e1a, e1b)
    diff12 = _cosine(e1a, e2a)
    diff22 = _cosine(e1b, e2a)
    cross = max(diff12, diff22)
    assert e1a.shape == (192,), f"unexpected embedding shape {e1a.shape}"
    assert same > 0.30, f"same-speaker cosine too low: {same:.3f}"
    assert same - cross > 0.20, f"speaker separation too small: {same:.3f} vs {cross:.3f}"
    assert float(abs((e1a - e1a_again)).max()) < 1e-4, "embedding is not deterministic"

    # Registry sanity check uses a relaxed threshold: with the engine default
    # 0.70, same-speaker material from this corpus scores below the cut and
    # must be calibrated with device/domain audio before release.
    registry = VoiceprintRegistry(backend=backend, min_score=0.50, min_margin=0.05)
    registry.enroll("spk1", s1a)
    identification = registry.identify(e1b)
    assert identification.matched and identification.speaker_id == "spk1"

    metrics = {
        "embedding_dim": int(e1a.shape[0]),
        "same_speaker_cosine": round(same, 4),
        "different_speaker_cosine": round(cross, 4),
        "self_repeat_max_abs_diff": float(abs((e1a - e1a_again)).max()),
        "registry_min_score_used": 0.50,
        "registry_identify": {
            "speaker_id": identification.speaker_id,
            "score": round(float(identification.score), 4),
            "margin": round(float(identification.margin), 4),
        },
        "engine_default_min_score": 0.70,
        "threshold_note": (
            "同人分数低于引擎默认 identity_min_score=0.70，"
            "上线前需用真机麦克风数据校准阈值"
        ),
    }
    summary = (
        f"CAM++ ONNX 192 维声纹：同人 cosine={same:.3f}，异人 cosine={cross:.3f}；"
        "注意同人分数低于默认 0.70 阈值，需真机校准"
    )
    return metrics, summary


def check_aec() -> Tuple[Dict[str, Any], str]:
    import numpy as np

    from rvi.backends.aec import LoopbackAec

    audio = _load_sample("speaker1_a_cn_16k.wav")[:16000]
    aec = LoopbackAec()
    reference = audio * 0.3
    mic = reference * 0.5
    result = aec.process(mic, reference, True, 16000)
    rms_in = float(np.sqrt(np.mean(mic.astype(np.float64) ** 2)))
    rms_out = float(np.sqrt(np.mean(result.clean.astype(np.float64) ** 2)))
    assert result.echo_active, "AEC did not flag echo on correlated reference"
    assert result.erle_db > 20.0, f"ERLE too low: {result.erle_db:.1f} dB"
    assert rms_out < rms_in * 0.2
    gated = aec.process(audio, None, True, 16000)
    assert gated.echo_active and gated.echo_probability == 1.0
    metrics = {
        "erle_db": round(float(result.erle_db), 2),
        "echo_active": bool(result.echo_active),
        "echo_probability": round(float(result.echo_probability), 4),
        "rms_in": rms_in,
        "rms_out": rms_out,
        "tts_no_reference_echo_active": bool(gated.echo_active),
        "model_weights": False,
    }
    summary = (
        f"LoopbackAec 宿主 DSP（非权重模型）：残留回声抑制 ERLE="
        f"{result.erle_db:.1f}dB，TTS 无参考时正确标记 echo_risk"
    )
    return metrics, summary


def check_tse() -> Tuple[Dict[str, Any], str]:
    import numpy as np

    from rvi.backends.base import BackendUnavailableError
    from rvi.backends.voiceprint_onnx import OnnxVoiceprintBackend
    from rvi.backends.wesep_tse import WesepOnlineBsrnnBackend

    s1 = _load_sample("speaker1_a_cn_16k.wav")
    s2 = _load_sample("speaker2_a_cn_16k.wav")
    n = min(int(s1.size), int(s2.size))
    mix = (s1[:n] + s2[:n]).astype(np.float32)
    reference = s1[:n]
    voiceprint = OnnxVoiceprintBackend()
    backend = WesepOnlineBsrnnBackend(voiceprint=voiceprint)
    cue = backend.register_reference(reference, speaker_id="spk1")
    started = time.time()
    output = backend.extract(mix, cue, 16000)
    elapsed = time.time() - started
    raw_si_sdr = _sisdr(mix, reference)
    tse_si_sdr = _sisdr(output, reference)
    improvement = tse_si_sdr - raw_si_sdr
    assert output.shape == mix.shape, f"output length {output.shape} != {mix.shape}"
    assert np.all(np.isfinite(output))
    assert improvement > 5.0, f"TSE SI-SDR improvement too small: {improvement:.2f} dB"

    # A cue from an unregistered different speaker must fail closed so the
    # engine can fall back to BSS rather than extracting the wrong target.
    mismatched_cue = voiceprint.extract(s2[:n], 16000)
    mismatch_rejected = False
    try:
        backend.extract(mix, mismatched_cue, 16000)
    except BackendUnavailableError:
        mismatch_rejected = True
    assert mismatch_rejected, "unregistered cue should be rejected by reference matching"

    metrics = {
        "input_seconds": round(n / 16000.0, 2),
        "raw_mixture_si_sdr_db": round(raw_si_sdr, 2),
        "tse_output_si_sdr_db": round(tse_si_sdr, 2),
        "si_sdr_improvement_db": round(improvement, 2),
        "output_samples": int(output.size),
        "unregistered_cue_rejected": mismatch_rejected,
        "inference_seconds": round(elapsed, 2),
    }
    summary = (
        f"WeSep BSRNN+ECAPA ONNX 目标说话人提取：SI-SDR "
        f"{raw_si_sdr:.2f}dB → {tse_si_sdr:.2f}dB（+{improvement:.2f}dB），"
        "未注册 cue 正确拒绝"
    )
    return metrics, summary


def check_diarization() -> Tuple[Dict[str, Any], str]:
    import numpy as np

    from rvi.backends.nemotron_diarization import NemotronDiarizationBackend

    s1 = _load_sample("speaker1_a_cn_16k.wav")[:32000]  # 2.0 s
    s2 = _load_sample("speaker2_a_cn_16k.wav")[:32000]  # 2.0 s
    silence = np.zeros(3200, dtype=np.float32)  # 0.2 s
    audio = np.concatenate([s1, silence, s2])
    backend = NemotronDiarizationBackend(device_map="cpu")
    results = []
    chunk = 5120  # 320 ms, matching engine config
    for start in range(0, audio.size, chunk):
        stop = min(start + chunk, int(audio.size))
        results.extend(
            backend.process_chunk(
                audio[start:stop], start, is_final=(stop == audio.size)
            )
        )
    results.extend(backend.flush())

    rows: Dict[int, Any] = {}
    for result in results:
        probs = np.asarray(result.probs, dtype=np.float32)
        assert probs.ndim == 2 and probs.shape[0] > 0
        hop = int(result.frame_hop_samples)
        assert hop > 0
        for i in range(probs.shape[0]):
            rows[int(result.start_sample) + i * hop] = probs[i]
    assert rows, "diarization produced no frames"

    def mean_probs(lo: int, hi: int) -> Any:
        vecs = [value for ts, value in rows.items() if lo <= ts < hi]
        assert vecs, f"no diarization rows in range [{lo}, {hi})"
        return np.mean(np.stack(vecs), axis=0)

    first = mean_probs(0, 32000)
    second = mean_probs(35200, 67200)
    first_slot = int(np.argmax(first))
    second_slot = int(np.argmax(second))
    first_prob = float(first[first_slot])
    second_prob = float(second[second_slot])
    assert first_slot != second_slot, (
        f"expected distinct slots, got {first_slot} and {second_slot}"
    )
    assert first_prob > 0.5 and second_prob > 0.5, (
        f"weak speaker probabilities: {first_prob:.3f}, {second_prob:.3f}"
    )
    metrics = {
        "audio_seconds": round(float(audio.size) / 16000.0, 2),
        "output_chunks": len(results),
        "frames": len(rows),
        "first_half_slot": first_slot,
        "first_half_prob": round(first_prob, 4),
        "second_half_slot": second_slot,
        "second_half_prob": round(second_prob, 4),
        "slot_probs": [round(float(x), 4) for x in first],
        "second_slot_probs": [round(float(x), 4) for x in second],
    }
    summary = (
        f"Nemotron-3 对话人分离流式推理 {metrics['audio_seconds']}s："
        f"前段 slot{first_slot}={first_prob:.2f}，后段 slot{second_slot}={second_prob:.2f}"
    )
    return metrics, summary


def check_bss() -> Tuple[Dict[str, Any], str]:
    import numpy as np

    from rvi.backends.mossformer2_bss import MossFormer2BssBackend

    s1 = _load_sample("speaker1_a_cn_16k.wav")[:32000]  # 2.0 s
    s2 = _load_sample("speaker2_a_cn_16k.wav")[:32000]
    mix = (s1 + s2).astype(np.float32)
    backend = MossFormer2BssBackend()
    started = time.time()
    sources = backend.separate(mix, sample_rate=16000, max_sources=2)
    elapsed = time.time() - started
    assert len(sources) == 2, f"expected 2 sources, got {len(sources)}"
    for source in sources:
        assert source.audio.shape == mix.shape, (
            f"source length {source.audio.shape} != {mix.shape}"
        )
        assert np.all(np.isfinite(source.audio))
    a, b = sources[0].audio, sources[1].audio
    direct = (_sisdr(a, s1), _sisdr(b, s2))
    cross = (_sisdr(a, s2), _sisdr(b, s1))
    if sum(direct) >= sum(cross):
        best1, best2 = direct
        assigned = [1, 2]
    else:
        best1, best2 = cross
        assigned = [2, 1]
    raw_si_sdr = _sisdr(mix, s1)
    assert best1 > 5.0 and best2 > 5.0, (
        f"BSS SI-SDR too low: {best1:.2f}, {best2:.2f}"
    )
    assert min(best1, best2) - raw_si_sdr > 5.0
    metrics = {
        "input_seconds": 2.0,
        "sources": len(sources),
        "raw_mixture_si_sdr_db": round(raw_si_sdr, 2),
        "source1_si_sdr_db": round(best1, 2),
        "source2_si_sdr_db": round(best2, 2),
        "assignment": assigned,
        "inference_seconds": round(elapsed, 2),
    }
    summary = (
        f"MossFormer2 本地 BSS：2s 混合 SI-SDR {raw_si_sdr:.2f}dB → "
        f"两路 {best1:.2f}/{best2:.2f}dB，耗时 {elapsed:.1f}s"
    )
    return metrics, summary


def check_engine() -> Tuple[Dict[str, Any], str]:
    import numpy as np

    from rvi.local_runtime import (
        build_local_backends,
        build_local_engine,
        register_speaker_reference,
    )

    s1 = _load_sample("speaker1_a_cn_16k.wav")
    backends = build_local_backends()
    engine = build_local_engine(backends=backends)
    profile = engine.enroll("spk1", s1)
    register_speaker_reference(backends, "spk1", s1, embedding=profile.embedding)

    silence = np.zeros(int(0.8 * 16000), dtype=np.float32)
    mic = np.concatenate([s1, silence])
    pad = (-mic.size) % 320
    if pad:
        mic = np.concatenate([mic, np.zeros(pad, dtype=np.float32)])
    events = []
    for start in range(0, mic.size, 320):
        events.extend(engine.process_chunk(mic[start : start + 320], None, None))
    events.extend(engine.wait_async(timeout=5.0))
    events.extend(engine.close())

    def of_type(event_type: str) -> List[Any]:
        return [event for event in events if getattr(event, "type", None) == event_type]

    finals = of_type("turn.final")
    assert len(finals) == 1, f"expected 1 turn.final, got {len(finals)}"
    final = finals[0]
    assert final.text.strip(), "engine turn.final has empty ASR text"
    assert final.language == "zh", f"unexpected language {final.language!r}"
    assert final.speaker_id == "spk1", (
        f"expected enrolled speaker spk1, got {final.speaker_id!r}"
    )
    assert final.source == "raw", f"unexpected route {final.source!r}"
    assert list(of_type("turn.revision")) == []
    metrics_snapshot = engine.metrics.snapshot()
    assert metrics_snapshot.get("asr_errors", 0) == 0
    metrics = {
        "audio_seconds": round(float(mic.size) / 16000.0, 2),
        "events": [getattr(event, "type", type(event).__name__) for event in events],
        "final": {
            "text": final.text,
            "speaker_id": final.speaker_id,
            "speaker_slot": final.speaker_slot,
            "identity_confidence": round(float(final.identity_confidence), 4),
            "source": final.source,
            "route_reason": getattr(final, "route_reason", ""),
            "language": final.language,
            "degraded": bool(final.degraded),
        },
        "metrics": {
            "chunks_processed": metrics_snapshot.get("chunks_processed"),
            "utterances_finalized": metrics_snapshot.get("utterances_finalized"),
            "voiceprint_evidences": metrics_snapshot.get("voiceprint_evidences"),
            "identities_resolved": metrics_snapshot.get("identities_resolved"),
            "asr_errors": metrics_snapshot.get("asr_errors"),
            "tse_routes": metrics_snapshot.get("tse_routes"),
            "bss_deferred_jobs": metrics_snapshot.get("bss_deferred_jobs"),
        },
    }
    summary = (
        f"全本地后端 VoiceInputEngine 单说话人闭环：AEC/VAD/Nemotron 分离/"
        f"CAM++ 身份/ASR 全部走本地权重，speaker={final.speaker_id} "
        f"conf={final.identity_confidence:.2f}，text={final.text}"
    )
    return metrics, summary


CHECKS: Dict[str, Callable[[], Tuple[Dict[str, Any], str]]] = {
    "vad": check_vad,
    "asr": check_asr,
    "voiceprint": check_voiceprint,
    "aec": check_aec,
    "tse": check_tse,
    "diarization": check_diarization,
    "bss": check_bss,
    "engine": check_engine,
}


# ---------------------------------------------------------------------------
# Worker / orchestrator
# ---------------------------------------------------------------------------
def _worker(name: str) -> int:
    for key, value in OFFLINE_ENV.items():
        os.environ[key] = value
    started = time.time()
    result: Dict[str, Any] = {"name": name}
    try:
        metrics, summary = CHECKS[name]()
        result.update(
            {
                "status": "passed",
                "elapsed_s": round(time.time() - started, 2),
                "peak_rss_mb": _rms_mb(),
                "metrics": metrics,
                "summary": summary,
            }
        )
        code = 0
    except Exception as exc:  # pragma: no cover - failure path
        traceback.print_exc()
        result.update(
            {
                "status": "failed",
                "elapsed_s": round(time.time() - started, 2),
                "peak_rss_mb": _rms_mb(),
                "error": f"{type(exc).__name__}: {exc}",
            }
        )
        code = 1
    print(f"\n{RESULT_PREFIX}{json.dumps(result, ensure_ascii=False)}", flush=True)
    return code


def _environment_info() -> Dict[str, Any]:
    import importlib.metadata as metadata

    versions: Dict[str, Optional[str]] = {}
    for name in (
        "torch",
        "torchaudio",
        "transformers",
        "funasr",
        "modelscope",
        "onnxruntime",
        "kaldi-native-fbank",
        "numpy",
        "soundfile",
    ):
        try:
            versions[name] = metadata.version(name)
        except Exception:
            versions[name] = None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "versions": versions,
    }


def _parse_worker(stdout: str) -> Optional[Dict[str, Any]]:
    for line in reversed(stdout.splitlines()):
        if line.startswith(RESULT_PREFIX):
            try:
                return json.loads(line[len(RESULT_PREFIX) :])
            except json.JSONDecodeError:
                return None
    return None


def run_checks(names: List[str]) -> Dict[str, Any]:
    env = os.environ.copy()
    env.update(OFFLINE_ENV)
    results: Dict[str, Any] = {}
    for name in names:
        print(f"[run] {name} ...", flush=True)
        started = time.time()
        try:
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--worker", name],
                cwd=str(ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=TIMEOUTS.get(name, 180),
            )
            parsed = _parse_worker(proc.stdout)
            if parsed is None:
                parsed = {
                    "name": name,
                    "status": "failed",
                    "elapsed_s": round(time.time() - started, 2),
                    "error": (
                        f"worker exited {proc.returncode} without result; "
                        f"stderr tail: {proc.stderr[-800:]}"
                    ),
                }
            elif proc.returncode != 0 and parsed.get("status") == "passed":
                parsed["status"] = "failed"
                parsed["error"] = f"worker exited {proc.returncode}"
        except subprocess.TimeoutExpired:
            parsed = {
                "name": name,
                "status": "failed",
                "elapsed_s": round(time.time() - started, 2),
                "error": f"timeout after {TIMEOUTS.get(name, 180)}s",
            }
        results[name] = parsed
        status = parsed.get("status")
        elapsed = parsed.get("elapsed_s", 0)
        detail = parsed.get("summary") or parsed.get("error", "")
        print(f"[{status}] {name} ({elapsed}s) {detail}", flush=True)
    return results


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=ORDER, help=argparse.SUPPRESS)
    parser.add_argument(
        "--only",
        default="all",
        help="all, comma-separated modules, or one of: " + ", ".join(ORDER),
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    if args.worker:
        return _worker(args.worker)

    if args.only == "all":
        names = list(ORDER)
    else:
        names = [item.strip() for item in args.only.split(",") if item.strip()]
        unknown = [name for name in names if name not in CHECKS]
        if unknown:
            parser.error(f"unknown module(s): {', '.join(unknown)}")
        names = [name for name in ORDER if name in names]

    # Existing passes are preserved when running a subset so the artifact
    # still reflects the last full verification for untouched modules.
    output = args.output.expanduser().resolve()
    existing: Dict[str, Any] = {}
    if output.is_file():
        try:
            existing = json.loads(output.read_text()).get("results", {})
        except Exception:
            existing = {}
    results = dict(existing) if args.only != "all" else {}
    results.update(run_checks(names))

    passed = bool(results) and all(
        item.get("status") == "passed" for item in results.values()
    )
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "verification_scope": (
            "项目本地模型真实权重 CPU 推理 smoke 验证；不代表 GPU/真机时延、"
            "准确率或发布门禁验收"
        ),
        "environment": _environment_info(),
        "offline_env": OFFLINE_ENV,
        "checks_run": names,
        "results": results,
        "passed": passed,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    total = len(results)
    ok = sum(1 for item in results.values() if item.get("status") == "passed")
    print(
        f"\n[总结] {ok}/{total} 项通过；结果已写入 {output}",
        flush=True,
    )
    print("[边界] 以上为 CPU 本地模型 smoke 验证；GPU/真机时延与发布门禁仍 pending。", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
