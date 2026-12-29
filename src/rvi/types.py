"""Data contracts shared by backends and the streaming engine."""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from typing import Any, ClassVar, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Backend I/O values
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AecResult:
    clean: np.ndarray
    echo_active: bool
    echo_probability: float
    erle_db: float


@dataclass(frozen=True)
class VadFrame:
    start_sample: int
    end_sample: int
    is_speech: bool
    probability: float


@dataclass(frozen=True)
class DiarizationResult:
    start_sample: int
    frame_hop_samples: int
    probs: np.ndarray  # shape [T, S]
    is_final: bool = False


@dataclass(frozen=True)
class IdentificationResult:
    speaker_id: Optional[str]
    score: float
    second_score: float
    margin: float
    matched: bool


@dataclass(frozen=True)
class VoiceProfile:
    speaker_id: str
    embedding: np.ndarray
    count: int = 1
    embeddings: Tuple[np.ndarray, ...] = ()


@dataclass(frozen=True)
class TseCapability:
    """Optional capability declaration for a TSE backend."""

    max_targets: int = 1
    supports_batch: bool = False
    supports_quality_score: bool = False


@dataclass(frozen=True)
class BssCapability:
    """Optional capability declaration for a BSS backend."""

    max_sources: int = 2
    supports_streaming: bool = False


@dataclass(frozen=True)
class TseTargetResult:
    speaker_key: str
    audio: Optional[np.ndarray] = None
    score: float = 1.0
    cancel_gain: Optional[float] = None
    error: Optional[str] = None


@dataclass(frozen=True)
class BssSource:
    audio: np.ndarray
    confidence: float = 1.0
    source_id: str = ""
    quality: float = 0.0
    activity_ms: int = 0
    embedding: Optional[np.ndarray] = None


@dataclass(frozen=True)
class AsrResult:
    text: str
    language: str = ""
    emotion: str = ""
    events: Tuple[str, ...] = ()


@dataclass(frozen=True)
class CorrectionContext:
    """Metadata passed to an optional post-ASR transcript corrector."""

    speaker_id: str = ""
    language: str = ""
    context: Tuple[str, ...] = ()
    glossary: Tuple[str, ...] = ()


@dataclass(frozen=True)
class SpeakerSegment:
    speaker_id: str
    text: str
    confidence: float = 0.0
    source: str = ""  # raw | tse | bss
    segment_id: str = ""
    fallback: bool = False
    route_reason: str = ""
    language: str = ""
    emotion: str = ""
    events: Tuple[str, ...] = ()
    start_sample: int = 0
    end_sample: int = 0


# ---------------------------------------------------------------------------
# Engine events
# ---------------------------------------------------------------------------
def _to_plain(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: _to_plain(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_to_plain(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _to_plain(v) for k, v in value.items()}
    return value


def event_to_dict(event: Any) -> dict:
    """Serialize an engine event (or nested dataclass) into plain JSON types."""
    if hasattr(event, "type") and is_dataclass(event):
        result = {"type": getattr(event, "type")}
        for f in fields(event):
            result[f.name] = _to_plain(getattr(event, f.name))
        return result
    return _to_plain(event)


@dataclass(frozen=True)
class SpeechStartedEvent:
    utt_id: str
    start_sample: int
    tts_active: bool = False
    type: ClassVar[str] = "speech.started"

    def to_dict(self) -> dict:
        return event_to_dict(self)


@dataclass(frozen=True)
class BargeInCandidateEvent:
    utt_id: str
    at_sample: int
    tts_active: bool = True
    type: ClassVar[str] = "barge_in.candidate"

    def to_dict(self) -> dict:
        return event_to_dict(self)


@dataclass(frozen=True)
class UtteranceDiscardedEvent:
    utt_id: str
    start_sample: int
    end_sample: int
    reason: str
    type: ClassVar[str] = "utterance.discarded"

    def to_dict(self) -> dict:
        return event_to_dict(self)


@dataclass(frozen=True)
class TurnFinalEvent:
    utt_id: str
    start_sample: int
    end_sample: int
    speech_start_sample: int
    speech_end_sample: int
    speaker_id: str
    overlap: bool
    source: str
    text: str
    identity_confidence: float = 0.0
    speaker_slot: Optional[int] = None
    track_id: Optional[str] = None
    overlap_ratio: float = 0.0
    language: str = ""
    emotion: str = ""
    events: Tuple[str, ...] = ()
    revision: int = 1
    degraded: bool = False
    route_reason: str = ""
    segments: Tuple[SpeakerSegment, ...] = ()
    uncovered_speakers: Tuple[str, ...] = ()
    missing_branches: Tuple[str, ...] = ()
    type: ClassVar[str] = "turn.final"

    def to_dict(self) -> dict:
        return event_to_dict(self)


EngineEvent = (
    SpeechStartedEvent
    | BargeInCandidateEvent
    | UtteranceDiscardedEvent
    | TurnFinalEvent
)


__all__: List[str] = [
    "AecResult",
    "AsrResult",
    "BargeInCandidateEvent",
    "BssCapability",
    "BssSource",
    "CorrectionContext",
    "DiarizationResult",
    "EngineEvent",
    "IdentificationResult",
    "SpeakerSegment",
    "SpeechStartedEvent",
    "TseCapability",
    "TseTargetResult",
    "TurnFinalEvent",
    "UtteranceDiscardedEvent",
    "VadFrame",
    "VoiceProfile",
    "event_to_dict",
]
