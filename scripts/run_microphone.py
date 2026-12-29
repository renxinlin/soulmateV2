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
  ``register_speaker_reference`` (run ``scripts/enroll_speaker.py`` one or more
  times / pass multiple ``--wav`` for one speaker, or load an existing registry
  via ``--registry``; reference WAVs are loaded from
  ``<registry dir>/voiceprint_refs`` and support multiple templates per
  speaker),
* on CPU-only hosts the model chain cannot keep up with real time (Nemotron
  diarization alone takes 100+ ms per 320 ms chunk); use a GPU for live input
  and preheat ASR/TSE/BSS before relying on latency numbers,
* optional post-ASR LLM correction is configured via ``--llm-*`` flags or
  ``RVI_LLM_*`` environment variables (server-side OpenAI-compatible
  ``/chat/completions`` endpoint; no local LLM weights are loaded).

Usage::

    python3 scripts/run_microphone.py --list-devices
    python3 scripts/run_microphone.py --input-device 0
    python3 scripts/run_microphone.py --input-device 0 --duration 10
    python3 scripts/run_microphone.py --device cuda:0 --device-map cuda:0
    python3 scripts/run_microphone.py --registry artifacts/voiceprints.json
    python3 scripts/run_microphone.py --llm-base-url http://127.0.0.1:8000/v1 \
        --llm-model qwen-chat --llm-prompt context_zh --llm-glossary 小伴,空调
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import time
from pathlib import Path
from typing import Any, List, Optional, Tuple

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
from rvi.prompts import load_system_prompt  # noqa: E402
from rvi.voiceprint_store import (  # noqa: E402
    load_wav,
    resolve_reference_paths,
)

DEFAULT_REGISTRY = ROOT / "artifacts" / "voiceprints.json"


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _default_registry_path() -> Path:
    return Path(
        os.environ.get("RVI_VOICEPRINT_REGISTRY", str(DEFAULT_REGISTRY))
    ).expanduser()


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
        "--rtf-avg-log",
        action=argparse.BooleanOptionalAction,
        default=_env_flag("RVI_RTF_AVG_LOG"),
        help=(
            "打印 FunASR tqdm 进度条与 rtf_avg 日志（默认关闭；"
            "可用 --rtf-avg-log 或 RVI_RTF_AVG_LOG=1 开启）"
        ),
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
        help="停止时等待在途异步重叠分支（TSE→残差 BSS→分路 ASR）收敛的秒数（默认 5）",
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
    parser.add_argument(
        "--llm-correction",
        dest="llm_mode",
        choices=("auto", "on", "off"),
        default=os.environ.get("RVI_LLM_CORRECTION", "auto"),
        help=(
            "LLM 转写纠错开关：auto 在提供 base-url/model 时启用，on 强制启用，"
            "off 关闭（默认 $RVI_LLM_CORRECTION 或 auto）"
        ),
    )
    parser.add_argument(
        "--llm-base-url",
        default=os.environ.get("RVI_LLM_BASE_URL", ""),
        help=(
            "OpenAI 兼容服务端根地址，如 http://127.0.0.1:8000/v1"
            "（默认 $RVI_LLM_BASE_URL）"
        ),
    )
    parser.add_argument(
        "--llm-model",
        default=os.environ.get("RVI_LLM_MODEL", ""),
        help="服务端模型名（默认 $RVI_LLM_MODEL）",
    )
    parser.add_argument(
        "--llm-prompt",
        default=os.environ.get("RVI_LLM_PROMPT", "general_zh"),
        help=(
            "内置提示词 profile：general_zh/conservative_zh/context_zh/general_en"
            "（默认 $RVI_LLM_PROMPT 或 general_zh）"
        ),
    )
    parser.add_argument(
        "--llm-timeout-ms",
        type=int,
        default=os.environ.get("RVI_LLM_TIMEOUT_MS", "1500"),
        help="单次纠错 HTTP 超时毫秒数（默认 $RVI_LLM_TIMEOUT_MS 或 1500）",
    )
    parser.add_argument(
        "--llm-temperature",
        type=float,
        default=os.environ.get("RVI_LLM_TEMPERATURE", "0.0"),
        help="采样温度，默认 0.0（默认 $RVI_LLM_TEMPERATURE）",
    )
    parser.add_argument(
        "--llm-max-tokens",
        type=int,
        default=os.environ.get("RVI_LLM_MAX_TOKENS", "256"),
        help="最大输出 token 数（默认 $RVI_LLM_MAX_TOKENS 或 256）",
    )
    parser.add_argument(
        "--llm-context-turns",
        type=int,
        default=os.environ.get("RVI_LLM_CONTEXT_TURNS", "2"),
        help="随请求携带的最近已确认转写轮数，0 关闭（默认 2）",
    )
    parser.add_argument(
        "--llm-glossary",
        default=os.environ.get("RVI_LLM_GLOSSARY", ""),
        help="领域词表，逗号分隔，如 '小伴,空调'（默认 $RVI_LLM_GLOSSARY）",
    )
    parser.add_argument(
        "--llm-api-key-env",
        default=os.environ.get("RVI_LLM_API_KEY_ENV", "RVI_LLM_API_KEY"),
        help=(
            "保存服务端 API Key 的环境变量名（只读取该变量，不通过命令行传 key；"
            "默认 $RVI_LLM_API_KEY_ENV 或 RVI_LLM_API_KEY）"
        ),
    )
    return parser.parse_args(argv)


def _split_glossary(raw: str) -> Tuple[str, ...]:
    cleaned = str(raw or "").replace("，", ",")
    return tuple(
        dict.fromkeys(
            item.strip() for item in cleaned.split(",") if item.strip()
        )
    )


def _build_engine_config(args: argparse.Namespace) -> EngineConfig:
    mode = str(args.llm_mode or "auto").strip().lower()
    if mode not in ("auto", "on", "off"):
        raise ValueError("--llm-correction 必须为 auto/on/off")
    base_url = str(args.llm_base_url or "").strip()
    model = str(args.llm_model or "").strip()
    if mode == "off":
        enabled = False
    elif mode == "on":
        if not base_url or not model:
            raise ValueError("--llm-correction on 需要同时提供 --llm-base-url 与 --llm-model")
        enabled = True
    else:
        if bool(base_url) != bool(model):
            raise ValueError(
                "--llm-base-url 与 --llm-model 必须同时提供才会启用 LLM 纠错"
            )
        enabled = bool(base_url and model)
    cfg = EngineConfig(
        rtf_avg_log_enabled=bool(args.rtf_avg_log),
        llm_correction_enabled=enabled,
        llm_base_url=base_url,
        llm_model=model,
        llm_api_key_env=str(args.llm_api_key_env or "").strip(),
        llm_timeout_ms=args.llm_timeout_ms,
        llm_prompt=str(args.llm_prompt or "").strip(),
        llm_temperature=args.llm_temperature,
        llm_max_tokens=args.llm_max_tokens,
        llm_context_turns=args.llm_context_turns,
        llm_glossary=_split_glossary(args.llm_glossary),
    )
    if cfg.llm_correction_enabled:
        load_system_prompt(cfg.llm_prompt)
    return cfg


def _log_llm_status(cfg: EngineConfig) -> None:
    if not cfg.llm_correction_enabled:
        print(
            "[LLM] 转写纠错未启用；可用 --llm-base-url/--llm-model 或 "
            "$RVI_LLM_BASE_URL/$RVI_LLM_MODEL 开启",
            file=sys.stderr,
            flush=True,
        )
        return
    env_name = cfg.llm_api_key_env
    key_state = (
        f"{env_name}={'已设置' if os.environ.get(env_name) else '未设置'}"
        if env_name
        else "未指定 API Key 环境变量"
    )
    print(
        f"[LLM] 转写纠错已启用：base_url={cfg.llm_base_url} "
        f"model={cfg.llm_model} prompt={cfg.llm_prompt} "
        f"timeout_ms={cfg.llm_timeout_ms} "
        f"context_turns={cfg.llm_context_turns} "
        f"glossary_terms={len(cfg.llm_glossary)} api_key={key_state}",
        file=sys.stderr,
        flush=True,
    )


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

    try:
        cfg = _build_engine_config(args)
    except ValueError as exc:
        print(f"LLM 配置错误: {exc}", file=sys.stderr)
        return 2
    _log_llm_status(cfg)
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
        speakers_with_refs = 0
        for profile in profiles:
            templates = profile.embeddings or (profile.embedding,)
            ref_paths = resolve_reference_paths(
                reference_dir, profile.speaker_id, len(templates)
            )
            speaker_refs = 0
            for template_index, (template, ref_path) in enumerate(
                zip(templates, ref_paths)
            ):
                if ref_path is None:
                    continue
                try:
                    ref_audio = load_wav(ref_path, cfg.sample_rate)
                    register_speaker_reference(
                        backends,
                        profile.speaker_id,
                        ref_audio,
                        embedding=template,
                    )
                    loaded_refs += 1
                    speaker_refs += 1
                except Exception as exc:
                    print(
                        f"[声纹] 说话人 {profile.speaker_id!r} 的 TSE 参考"
                        f" #{template_index} 加载失败 ({ref_path}): {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
            if speaker_refs:
                speakers_with_refs += 1
        print(
            f"[声纹] 已加载 {len(profiles)} 个说话人（TSE 参考 {loaded_refs} 条，"
            f"覆盖 {speakers_with_refs} 个说话人）："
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
