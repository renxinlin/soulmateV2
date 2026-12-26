#!/usr/bin/env python3
"""Enroll a speaker voiceprint from a WAV file for live microphone runs.

The script extracts a CAM++ embedding with the project-local voiceprint model,
applies the engine quality gates (duration >= 1.5 s, RMS, clean speech), stores
the profile in a 0600 JSON registry, and saves the normalized 16 kHz reference
waveform used by the local WeSep TSE runner.  ``run_microphone.py`` loads the
same registry and reference directory on startup.

Examples::

    python3 scripts/enroll_speaker.py alice \\
        --wav models/samples/speaker1_a_cn_16k.wav
    python3 scripts/enroll_speaker.py alice \\
        --wav /path/to/clean_16k_mono.wav \\
        --registry /data/voiceprints.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rvi.config import EngineConfig  # noqa: E402
from rvi.core.registry import EnrollmentRejected, VoiceprintRegistry  # noqa: E402
from rvi.local_runtime import (  # noqa: E402
    build_local_backends,
    build_local_engine,
    register_speaker_reference,
)

DEFAULT_REGISTRY = ROOT / "artifacts" / "voiceprints.json"


def _default_registry_path() -> Path:
    return Path(
        os.environ.get("RVI_VOICEPRINT_REGISTRY", str(DEFAULT_REGISTRY))
    ).expanduser()


def _safe_name(speaker_id: str) -> str:
    cleaned = "".join(
        ch if (ch.isalnum() or ch in "-_.") else "_" for ch in speaker_id.strip()
    )
    return cleaned or "speaker"


def _load_wav(path: Path, target_sr: int) -> np.ndarray:
    import soundfile as sf  # type: ignore

    audio, sample_rate = sf.read(str(path), dtype="float32", always_2d=False)
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1).astype(np.float32)
    if arr.ndim != 1:
        raise ValueError(f"audio must be mono (got shape {arr.shape})")
    if arr.size == 0:
        raise ValueError("audio file is empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("audio contains non-finite samples")
    if int(sample_rate) != target_sr:
        from scipy.signal import resample_poly  # type: ignore

        g = math.gcd(int(sample_rate), int(target_sr))
        arr = resample_poly(
            arr, int(target_sr) // g, int(sample_rate) // g
        ).astype(np.float32)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="从 WAV 文件注册说话人声纹并保存 TSE 参考（16 kHz 单声道）"
    )
    parser.add_argument("speaker_id", help="说话人标识，例如 alice")
    parser.add_argument("--wav", required=True, help="干净单人语音 WAV 文件路径")
    parser.add_argument(
        "--registry",
        default=None,
        help=(
            "声纹库 JSON 路径（默认 $RVI_VOICEPRINT_REGISTRY 或 "
            f"{DEFAULT_REGISTRY}）"
        ),
    )
    parser.add_argument(
        "--reference-dir",
        default=None,
        help="TSE 参考音频保存目录（默认 <registry 所在目录>/voiceprint_refs）",
    )
    parser.add_argument("--device", default="cpu", help="声纹/模型运行设备（默认 cpu）")
    parser.add_argument(
        "--device-map",
        default=None,
        help="Diarization device_map（默认与 --device 一致）",
    )
    return parser.parse_args(argv)


def _write_reference_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    import soundfile as sf  # type: ignore

    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path.parent, 0o700)
    except OSError:
        pass
    tmp = path.with_name(path.name + ".tmp.wav")
    sf.write(str(tmp), audio, sample_rate, subtype="FLOAT")
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)
    os.chmod(path, 0o600)


def main(argv: Optional[List[str]] = None) -> int:
    args = _parse_args(argv)
    cfg = EngineConfig()
    registry_path = (
        Path(args.registry).expanduser().resolve()
        if args.registry
        else _default_registry_path().resolve()
    )
    reference_dir = (
        Path(args.reference_dir).expanduser().resolve()
        if args.reference_dir
        else registry_path.parent / "voiceprint_refs"
    )
    device_map = args.device_map if args.device_map is not None else args.device

    try:
        audio = _load_wav(Path(args.wav).expanduser(), cfg.sample_rate)
    except Exception as exc:
        print(f"读取音频失败: {exc}", file=sys.stderr)
        return 2

    backends = build_local_backends(
        cfg, device=args.device, device_map=device_map
    )
    registry = VoiceprintRegistry(
        backend=backends.voiceprint,
        sample_rate=cfg.sample_rate,
        min_enroll_ms=cfg.voiceprint_min_enroll_ms,
        min_rms=cfg.voiceprint_min_rms,
        min_score=cfg.identity_min_score,
        min_margin=cfg.identity_min_margin,
    )
    if registry_path.is_file():
        try:
            registry.load(str(registry_path))
        except Exception as exc:
            print(f"加载已有声纹库失败 {registry_path}: {exc}", file=sys.stderr)
            return 1
    engine = build_local_engine(cfg, backends=backends, registry=registry)

    try:
        profile = engine.enroll(args.speaker_id, audio)
    except EnrollmentRejected as exc:
        print(
            f"注册被拒绝: reason={exc.reason} message={exc}",
            file=sys.stderr,
        )
        return 1
    except Exception as exc:
        print(f"声纹注册失败: {exc}", file=sys.stderr)
        return 1

    try:
        saved_path = registry.save(str(registry_path))
        register_speaker_reference(
            backends, args.speaker_id, audio, embedding=profile.embedding
        )
        reference_path = reference_dir / f"{_safe_name(args.speaker_id)}.wav"
        _write_reference_wav(reference_path, audio, cfg.sample_rate)
    except Exception as exc:
        print(f"保存声纹/参考失败: {exc}", file=sys.stderr)
        return 1

    result: Any = {
        "speaker_id": profile.speaker_id,
        "profile_count": int(profile.count),
        "duration_ms": round(audio.size * 1000.0 / cfg.sample_rate, 1),
        "sample_rate": cfg.sample_rate,
        "registry": saved_path,
        "reference_wav": str(reference_path),
        "note": "声纹与参考音频包含生物特征，已按 0600 保存；请勿提交到仓库",
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
