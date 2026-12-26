#!/usr/bin/env python3
"""Run the voice input engine end-to-end on a live microphone.

Captures 16 kHz mono float32 audio in 20 ms chunks from a microphone via
``sounddevice`` and feeds them into the project-local ``VoiceInputEngine``
(FSMN-VAD, Nemotron-3-Diarization, CAM++ voiceprint, WeSep TSE, MossFormer2
BSS and SenseVoice ASR).  Emitted events are printed as JSON lines.

This script is a minimal host adapter for manual/real-device use:

* it opens the microphone with ``tts_active=False`` and no AEC reference, so
  no TTS playback echo cancellation is performed; when playing TTS, a host
  must provide an aligned ``ref`` chunk and ``tts_active=True`` to
  ``engine.process_chunk`` (see docs/06 section 2/9),
* speaker identity and TSE target cues require prior voiceprint enrollment /
  ``register_speaker_reference`` (run ``scripts/enroll_speaker.py`` or pass
  ``--registry`` to load an existing registry; reference WAVs are loaded from
  ``<registry dir>/voiceprint_refs``),
* on CPU-only hosts the model chain cannot keep up with real time (Nemotron
  diarization alone takes 100+ ms per 320 ms chunk); use a GPU for live input
  and preheat ASR/TSE/BSS before relying on latency numbers.

Usage::

    python3 scripts/run_microphone.py --list-devices
    python3 scripts/run_microphone.py --input-device 0
    python3 scripts/run_microphone.py --input-device 0 --duration 10
    python3 scripts/run_microphone.py --device cuda:0 --device-map cuda:0
    python3 scripts/run_microphone.py --registry artifacts/voiceprints.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import sys
import time
from pathlib import Path
from typing import Any, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rvi.config import EngineConfig  # noqa: E402
from rvi.core.registry import VoiceprintRegistry  # noqa: E402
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
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"invalid reference audio shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("reference audio contains non-finite samples")
    if int(sample_rate) != target_sr:
        from scipy.signal import resample_poly  # type: ignore

        g = math.gcd(int(sample_rate), int(target_sr))
        arr = resample_poly(
            arr, int(target_sr) // g, int(sample_rate) // g
        ).astype(np.float32)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="用项目本地真实模型实时监听麦克风并输出语音事件（20 ms chunk）"
    )
    parser.add_argument(
        "--list-devices", action="store_true", help="列出 sounddevice 音频设备后退出"
    )
    parser.add_argument(
        "--input-device",
        default=None,
        help="sounddevice 输入设备编号或名称（默认系统默认输入）",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="VAD/ASR 运行设备，如 cpu 或 cuda:0（默认 cpu）",
    )
    parser.add_argument(
        "--device-map",
        default=None,
        help="Diarization device_map（默认与 --device 一致）",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="运行秒数；0 表示持续运行直到 Ctrl+C（默认 0）",
    )
    parser.add_argument(
        "--warmup-ms",
        type=int,
        default=1000,
        help="开麦前送入静音预热 VAD/Diar 的毫秒数（默认 1000）",
    )
    parser.add_argument(
        "--async-timeout",
        type=float,
        default=5.0,
        help="停止时等待在途异步 BSS 修订的秒数（默认 5）",
    )
    parser.add_argument(
        "--registry",
        default=None,
        help=(
            "声纹库 JSON 路径（默认 $RVI_VOICEPRINT_REGISTRY 或 "
            f"{DEFAULT_REGISTRY}）；存在时自动加载说话人"
        ),
    )
    parser.add_argument(
        "--reference-dir",
        default=None,
        help="TSE 参考音频目录（默认 <registry 所在目录>/voiceprint_refs）",
    )
    return parser.parse_args(argv)


def _emit(events: List[Any]) -> None:
    for event in events:
        print(json.dumps(event.to_dict(), ensure_ascii=False), flush=True)


def main(argv: Optional[List[str]] = None) -> int:
    args = _parse_args(argv)
    try:
        import sounddevice as sd  # type: ignore
    except Exception as exc:  # pragma: no cover - depends on host audio stack
        print(
            f"无法导入 sounddevice（请安装 sounddevice 与系统 PortAudio）: {exc}",
            file=sys.stderr,
        )
        return 2

    if args.list_devices:
        print(sd.query_devices())
        return 0

    cfg = EngineConfig()
    chunk_samples = cfg.sample_rate * cfg.process_ms // 1000
    if chunk_samples <= 0:
        raise RuntimeError(f"invalid engine chunk size: {chunk_samples}")

    device_map = args.device_map if args.device_map is not None else args.device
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
            print(f"加载声纹库失败 {registry_path}: {exc}", file=sys.stderr)
            return 1
        profiles = registry.list()
        loaded_refs = 0
        for profile in profiles:
            ref_path = reference_dir / f"{_safe_name(profile.speaker_id)}.wav"
            if not ref_path.is_file():
                continue
            try:
                ref_audio = _load_wav(ref_path, cfg.sample_rate)
                register_speaker_reference(
                    backends,
                    profile.speaker_id,
                    ref_audio,
                    embedding=profile.embedding,
                )
                loaded_refs += 1
            except Exception as exc:
                print(
                    f"[声纹] 说话人 {profile.speaker_id!r} 的 TSE 参考加载失败: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
        print(
            f"[声纹] 已加载 {len(profiles)} 个说话人（TSE 参考 {loaded_refs} 个）："
            + ", ".join(p.speaker_id for p in profiles),
            file=sys.stderr,
            flush=True,
        )
    else:
        print(
            f"[声纹] 未找到声纹库 {registry_path}；可用 scripts/enroll_speaker.py 注册",
            file=sys.stderr,
            flush=True,
        )
    engine = build_local_engine(cfg, backends=backends, registry=registry)

    # Warm up VAD/Diar model loading with silence so the first live chunk does
    # not stall for seconds.  ASR/TSE/BSS still load lazily on first use.
    warmup_chunks = max(0, int(args.warmup_ms)) * cfg.sample_rate // 1000 // chunk_samples
    if warmup_chunks:
        silence = np.zeros(chunk_samples, dtype=np.float32)
        print(
            f"[预热] 送入 {args.warmup_ms} ms 静音加载 VAD/Diar ...",
            file=sys.stderr,
            flush=True,
        )
        for _ in range(warmup_chunks):
            engine.process_chunk(silence, ref=None, tts_active=False)

    audio_q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=256)
    dropped_blocks = 0

    def callback(indata, frames, time_info, status) -> None:  # type: ignore[no-untyped-def]
        nonlocal dropped_blocks
        if status:
            print(f"[音频状态] {status}", file=sys.stderr, flush=True)
        try:
            audio_q.put_nowait(indata[:, 0].copy())
        except queue.Full:
            dropped_blocks += 1

    buffer = np.zeros(0, dtype=np.float32)
    processed_chunks = 0
    deadline = (
        time.monotonic() + args.duration if args.duration and args.duration > 0 else None
    )
    exit_code = 0
    try:
        with sd.InputStream(
            samplerate=cfg.sample_rate,
            channels=1,
            dtype="float32",
            blocksize=chunk_samples,
            device=args.input_device,
            callback=callback,
        ):
            print(
                "[监听] 麦克风已启动（16 kHz 单声道，20 ms chunk）；Ctrl+C 停止",
                file=sys.stderr,
                flush=True,
            )
            while deadline is None or time.monotonic() < deadline:
                timeout = 0.1
                if deadline is not None:
                    timeout = max(0.0, min(0.1, deadline - time.monotonic()))
                try:
                    data = audio_q.get(timeout=timeout)
                except queue.Empty:
                    continue
                buffer = np.concatenate((buffer, data))
                while buffer.size >= chunk_samples:
                    if deadline is not None and time.monotonic() >= deadline:
                        break
                    chunk = buffer[:chunk_samples].copy()
                    buffer = buffer[chunk_samples:]
                    _emit(
                        engine.process_chunk(chunk, ref=None, tts_active=False)
                    )
                    processed_chunks += 1
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        print(f"麦克风采集或引擎处理失败: {exc}", file=sys.stderr)
        exit_code = 1
    finally:
        print("[停止] 收取异步结果并关闭引擎 ...", file=sys.stderr, flush=True)
        try:
            _emit(engine.wait_async(timeout=max(0.0, args.async_timeout)))
            _emit(engine.close())
        finally:
            print(
                f"[完成] processed_chunks={processed_chunks} "
                f"dropped_callback_blocks={dropped_blocks} "
                f"metrics={json.dumps(engine.metrics.snapshot(), ensure_ascii=False)}",
                file=sys.stderr,
                flush=True,
            )
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
