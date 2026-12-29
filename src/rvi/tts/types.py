"""Value objects, exceptions, cancellation and protocols for TTS integration."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Iterator, Mapping, Optional, Protocol, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------
class TtsError(RuntimeError):
    """Base error for the optional TTS integration package."""


class TtsBackendError(TtsError):
    """Synthesis/backend failure."""


class TtsUnavailableError(TtsBackendError):
    """TTS backend or model is unavailable/missing."""


class TtsCancelledError(TtsError):
    """Operation cancelled through a :class:`CancelToken`."""


# ---------------------------------------------------------------------------
# Value objects
# ---------------------------------------------------------------------------
def _mono_float32(samples: object, *, name: str, allow_empty: bool = False) -> np.ndarray:
    try:
        arr = np.asarray(samples, dtype=np.float32)
    except Exception as exc:
        raise ValueError(f"{name} must be a 1-D float32 array") from exc
    if arr.ndim != 1:
        raise ValueError(f"{name} must be mono 1-D")
    if not allow_empty and arr.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite samples")
    return np.array(arr, dtype=np.float32, copy=True)


@dataclass(frozen=True)
class AudioFormat:
    sample_rate: int = 16000
    channels: int = 1
    sample_dtype: str = "float32"

    def __post_init__(self) -> None:
        if int(self.sample_rate) != self.sample_rate or self.sample_rate <= 0:
            raise ValueError("sample_rate must be a positive integer")
        if self.channels != 1:
            raise ValueError("only mono (channels=1) audio is supported")
        if self.sample_dtype != "float32":
            raise ValueError("only float32 audio is supported")


@dataclass(frozen=True)
class TtsVoice:
    voice_id: str
    language: str = ""
    display_name: str = ""
    sample_rate: int = 16000

    def __post_init__(self) -> None:
        if not isinstance(self.voice_id, str) or not self.voice_id.strip():
            raise ValueError("voice_id must be a non-empty string")
        if int(self.sample_rate) != self.sample_rate or self.sample_rate <= 0:
            raise ValueError("sample_rate must be a positive integer")


@dataclass(frozen=True)
class TtsRequest:
    text: str
    language: str = "ZH"
    voice_id: str = ""
    speed: float = 1.0
    volume: float = 1.0
    sample_rate: int = 16000
    stream: bool = True
    request_id: str = ""
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("text must be a non-empty string")
        if not (self.speed > 0.0) or not np.isfinite(self.speed):
            raise ValueError("speed must be a positive finite number")
        if not (0.0 <= self.volume <= 1.0) or not np.isfinite(self.volume):
            raise ValueError("volume must be a finite number in [0, 1]")
        if int(self.sample_rate) != self.sample_rate or self.sample_rate <= 0:
            raise ValueError("sample_rate must be a positive integer")
        if not isinstance(self.extra, Mapping):
            raise ValueError("extra must be a mapping")
        object.__setattr__(self, "extra", dict(self.extra))


@dataclass(frozen=True)
class AudioChunk:
    samples: np.ndarray
    sample_rate: int
    seq: int = 0
    is_final: bool = False
    text_span: Tuple[int, int] = (0, 0)

    def __post_init__(self) -> None:
        arr = _mono_float32(self.samples, name="samples")
        object.__setattr__(self, "samples", arr)
        if int(self.sample_rate) != self.sample_rate or self.sample_rate <= 0:
            raise ValueError("sample_rate must be a positive integer")
        if int(self.seq) != self.seq or self.seq < 0:
            raise ValueError("seq must be a non-negative integer")
        if len(self.text_span) != 2:
            raise ValueError("text_span must be a (start, end) pair")
        start, end = self.text_span
        if int(start) != start or int(end) != end or start < 0 or end < start:
            raise ValueError("text_span must be a non-negative ordered pair")


@dataclass(frozen=True)
class TtsAudio:
    samples: np.ndarray
    sample_rate: int
    duration_ms: int = 0

    def __post_init__(self) -> None:
        arr = _mono_float32(self.samples, name="samples")
        object.__setattr__(self, "samples", arr)
        if int(self.sample_rate) != self.sample_rate or self.sample_rate <= 0:
            raise ValueError("sample_rate must be a positive integer")
        if int(self.duration_ms) != self.duration_ms or self.duration_ms < 0:
            raise ValueError("duration_ms must be a non-negative integer")
        if self.duration_ms == 0:
            computed = int(round(arr.size * 1000.0 / float(self.sample_rate)))
            object.__setattr__(self, "duration_ms", max(1, computed) if arr.size else 0)


# ---------------------------------------------------------------------------
# Cancellation and handle
# ---------------------------------------------------------------------------
class CancelToken:
    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def raise_if_cancelled(self) -> None:
        if self._event.is_set():
            raise TtsCancelledError("TTS operation cancelled")


class TtsHandle:
    """Handle for a queued/playing TTS request."""

    def __init__(
        self,
        request_id: str,
        *,
        token: Optional[CancelToken] = None,
        cancel_callback: Optional[Callable[["TtsHandle"], None]] = None,
    ) -> None:
        self._request_id = str(request_id)
        self._token = token or CancelToken()
        self._cancel_callback = cancel_callback
        self._lock = threading.Lock()
        self._done = threading.Event()
        self._cancelled = False
        self._error: Optional[BaseException] = None

    @property
    def request_id(self) -> str:
        return self._request_id

    @property
    def done(self) -> bool:
        return self._done.is_set()

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    @property
    def error(self) -> Optional[BaseException]:
        return self._error

    def cancel(self) -> None:
        with self._lock:
            if self._done.is_set() or self._cancelled:
                return
            self._cancelled = True
            self._token.cancel()
            callback = self._cancel_callback
        if callback is not None:
            callback(self)

    def wait(self, timeout: Optional[float] = None) -> bool:
        return self._done.wait(timeout)

    # Internal completion used by TtsSession.
    def _complete(
        self,
        *,
        cancelled: bool = False,
        error: Optional[BaseException] = None,
    ) -> bool:
        with self._lock:
            if self._done.is_set():
                return False
            if cancelled:
                self._cancelled = True
            self._error = error
            self._done.set()
            return True


# ---------------------------------------------------------------------------
# State / events / snapshot
# ---------------------------------------------------------------------------
class TtsState(str, Enum):
    IDLE = "idle"
    LOADING = "loading"
    SYNTHESIZING = "synthesizing"
    PLAYING = "playing"
    STOPPING = "stopping"
    ERROR = "error"
    CLOSED = "closed"


_EVENT_KINDS = frozenset(
    {"started", "playback_started", "finished", "interrupted", "error"}
)


@dataclass(frozen=True)
class TtsEvent:
    kind: str
    request_id: str
    at_sample: int = 0
    detail: str = ""

    def __post_init__(self) -> None:
        if self.kind not in _EVENT_KINDS:
            raise ValueError(f"unknown TTS event kind: {self.kind!r}")
        if int(self.at_sample) != self.at_sample or self.at_sample < 0:
            raise ValueError("at_sample must be a non-negative integer")


@dataclass(frozen=True)
class PlaybackAecSnapshot:
    """Reference bundle passed by business loop into ``engine.process_chunk``."""

    ref: Optional[np.ndarray] = None
    tts_active: bool = False
    reference_quality: str = "missing"
    playback_epoch: int = 0

    def __post_init__(self) -> None:
        if self.reference_quality not in ("aligned", "estimated", "missing"):
            raise ValueError(
                "reference_quality must be aligned, estimated or missing"
            )
        if self.ref is not None:
            arr = _mono_float32(self.ref, name="ref")
            object.__setattr__(self, "ref", arr)
        if int(self.playback_epoch) != self.playback_epoch or self.playback_epoch < 0:
            raise ValueError("playback_epoch must be a non-negative integer")

    def __iter__(self) -> Iterator[object]:
        yield self.ref
        yield bool(self.tts_active)


# ---------------------------------------------------------------------------
# Protocols
# ---------------------------------------------------------------------------
class TtsBackend(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def output_format(self) -> AudioFormat: ...

    @property
    def supports_streaming(self) -> bool: ...

    def load(self, config: Any) -> None: ...

    def warmup(self) -> None: ...

    def list_voices(self) -> Tuple[TtsVoice, ...]: ...

    def synthesize(
        self, request: TtsRequest, cancel: Optional[CancelToken] = None
    ) -> TtsAudio: ...

    def stream(
        self, request: TtsRequest, cancel: Optional[CancelToken] = None
    ) -> Iterator[AudioChunk]: ...

    def close(self) -> None: ...


class PlaybackSink(Protocol):
    @property
    def format(self) -> AudioFormat: ...

    @property
    def is_playing(self) -> bool: ...

    def open(self, fmt: AudioFormat) -> None: ...

    def start(self) -> None: ...

    def write(self, chunk: AudioChunk) -> None: ...

    def stop(self, fade_out_ms: int = 0) -> None: ...

    def close(self) -> None: ...

    def set_played_callback(
        self, callback: Callable[[int, np.ndarray], None]
    ) -> None: ...


class PlaybackReferenceTap(Protocol):
    def on_played(self, start_sample: int, samples: np.ndarray) -> None: ...

    def reset(self) -> None: ...


__all__ = [
    "AudioChunk",
    "AudioFormat",
    "CancelToken",
    "PlaybackAecSnapshot",
    "PlaybackReferenceTap",
    "PlaybackSink",
    "TtsAudio",
    "TtsBackend",
    "TtsBackendError",
    "TtsCancelledError",
    "TtsError",
    "TtsEvent",
    "TtsHandle",
    "TtsRequest",
    "TtsState",
    "TtsUnavailableError",
    "TtsVoice",
]
