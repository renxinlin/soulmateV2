"""Optional TTS integration package (MeloTTS adapter + AEC reference bridge).

This package belongs to the business/host side and is intentionally decoupled
from ``rvi.core`` / ``VoiceInputEngine``. Importing it must not import
MeloTTS or any playback device library until a backend is actually loaded.
"""

from __future__ import annotations

from typing import Optional

from .aec_bridge import TtsAecBridge
from .audio import resample_linear, slice_samples
from .config import TtsConfig
from .melotts_backend import MeloTtsBackend
from .reference import EchoReferenceBuffer
from .session import TtsSession
from .types import (
    AudioChunk,
    AudioFormat,
    CancelToken,
    PlaybackAecSnapshot,
    PlaybackReferenceTap,
    PlaybackSink,
    TtsAudio,
    TtsBackend,
    TtsBackendError,
    TtsCancelledError,
    TtsError,
    TtsEvent,
    TtsHandle,
    TtsRequest,
    TtsState,
    TtsUnavailableError,
    TtsVoice,
)


def create_tts_backend(config: Optional[TtsConfig] = None) -> TtsBackend:
    cfg = config or TtsConfig()
    if not cfg.enabled:
        raise TtsUnavailableError(
            "TTS is disabled (set TtsConfig.enabled=True to enable it)"
        )
    if cfg.backend == "melotts":
        return MeloTtsBackend(cfg)
    raise TtsUnavailableError(f"unsupported TTS backend: {cfg.backend!r}")


def create_tts_session(
    backend: TtsBackend,
    sink,
    *,
    config: Optional[TtsConfig] = None,
    **kwargs,
) -> TtsSession:
    return TtsSession(backend, sink, config=config, **kwargs)


__all__ = [
    "AudioChunk",
    "AudioFormat",
    "CancelToken",
    "EchoReferenceBuffer",
    "MeloTtsBackend",
    "PlaybackAecSnapshot",
    "PlaybackReferenceTap",
    "PlaybackSink",
    "TtsAecBridge",
    "TtsAudio",
    "TtsBackend",
    "TtsBackendError",
    "TtsCancelledError",
    "TtsConfig",
    "TtsError",
    "TtsEvent",
    "TtsHandle",
    "TtsRequest",
    "TtsSession",
    "TtsState",
    "TtsUnavailableError",
    "TtsVoice",
    "create_tts_backend",
    "create_tts_session",
    "resample_linear",
    "slice_samples",
]
