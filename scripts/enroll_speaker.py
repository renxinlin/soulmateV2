#!/usr/bin/env python3
"""Enroll one speaker's voiceprints from one or more WAV files.

The script extracts CAM++ embeddings with the project-local voiceprint model,
applies the engine quality gates (duration >= 1.5 s, RMS, clean speech), stores
one or more normalized templates per speaker in a 0600 JSON registry, and saves
the normalized 16 kHz reference waveforms used by the local WeSep TSE runner.
``--wav`` can be repeated to register multiple voiceprints/templates for the
same speaker; invoke the script again with another speaker id to build a
multi-speaker registry.  ``run_microphone.py`` loads the same registry and all
reference WAVs on startup.

Examples::

    python3 scripts/enroll_speaker.py alice \\
        --wav models/samples/speaker1_a_cn_16k.wav \\
        --wav models/samples/speaker1_b_cn_16k.wav
    python3 scripts/enroll_speaker.py bob \\
        --wav models/samples/speaker2_a_cn_16k.wav
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, List, Optional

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
from rvi.voiceprint_store import (  # noqa: E402
    load_wav,
    reference_path,
    write_reference_wav,
)

DEFAULT_REGISTRY = ROOT / "artifacts" / "voiceprints.json"


def _default_registry_path() -> Path:
    return Path(
        os.environ.get("RVI_VOICEPRINT_REGISTRY", str(DEFAULT_REGISTRY))
    ).expanduser()


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="从 WAV 文件注册说话人声纹并保存 TSE 参考（16 kHz 单声道）"
    )
    parser.add_argument("speaker_id", help="说话人标识，例如 alice")
    parser.add_argument(
        "--wav",
        action="append",
        required=True,
        help=(
            "干净单人语音 WAV 文件路径；可重复传入多次，为同一说话人注册多条声纹"
            "并分别保存 TSE 参考"
        ),
    )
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

    wav_paths = [Path(item).expanduser() for item in args.wav]
    audios: List[Any] = []
    for wav_path in wav_paths:
        try:
            audios.append(load_wav(wav_path, cfg.sample_rate))
        except Exception as exc:
            print(f"读取音频失败 {wav_path}: {exc}", file=sys.stderr)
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

    template_entries: List[dict] = []
    written_refs: List[Path] = []
    profile = None

    def cleanup_refs() -> None:
        for ref_path in written_refs:
            try:
                ref_path.unlink()
            except OSError:
                pass

    try:
        for source_path, audio in zip(wav_paths, audios):
            profile = engine.enroll(args.speaker_id, audio)
            template_index = max(0, len(profile.embeddings) - 1)
            ref_path = reference_path(
                reference_dir, profile.speaker_id, template_index
            )
            existed = ref_path.is_file()
            write_reference_wav(ref_path, audio, cfg.sample_rate)
            if not existed:
                written_refs.append(ref_path)
            register_speaker_reference(
                backends,
                profile.speaker_id,
                audio,
                embedding=profile.embeddings[template_index]
                if profile.embeddings
                else profile.embedding,
            )
            template_entries.append(
                {
                    "template_index": template_index,
                    "source_wav": str(source_path.resolve()),
                    "reference_wav": str(ref_path),
                    "duration_ms": round(
                        audio.size * 1000.0 / cfg.sample_rate, 1
                    ),
                }
            )
    except EnrollmentRejected as exc:
        cleanup_refs()
        print(
            f"注册被拒绝: reason={exc.reason} message={exc}",
            file=sys.stderr,
        )
        return 1
    except Exception as exc:
        cleanup_refs()
        print(f"声纹注册失败: {exc}", file=sys.stderr)
        return 1

    try:
        saved_path = registry.save(str(registry_path))
    except Exception as exc:
        cleanup_refs()
        print(f"保存声纹库失败: {exc}", file=sys.stderr)
        return 1

    template_count = len(profile.embeddings) if profile is not None else 0
    result: Any = {
        "speaker_id": profile.speaker_id if profile is not None else args.speaker_id,
        "profile_count": int(profile.count) if profile is not None else 0,
        "template_count": template_count,
        "templates": template_entries,
        "registry": saved_path,
        "note": "声纹与参考音频包含生物特征，已按 0600 保存；请勿提交到仓库",
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
