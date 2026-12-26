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
  ``register_speaker_reference`` (see docs/06 section 5/6),
* on CPU-only hosts the model chain cannot keep up with real time (Nemotron
  diarization alone takes 100+ ms per 320 ms chunk); use a GPU for live input
  and preheat ASR/TSE/BSS before relying on latency numbers.

Usage::

    python3 scripts/run_microphone.py --list-devices
    python3 scripts/run_microphone.py --input-device 0
    python3 scripts/run_microphone.py --input-device 0 --duration 10
    python3 scripts/run_microphone.py --device cuda:0 --device-map cuda:0
"""

from __future__ import annotations

import argparse
import json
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
from rvi.local_runtime import build_local_engine  # noqa: E402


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
    engine = build_local_engine(cfg, device=args.device, device_map=device_map)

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
