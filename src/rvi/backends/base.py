"""Backend protocols injected into the voice input engine."""

from __future__ import annotations

from typing import List, Optional, Protocol, runtime_checkable

import numpy as np

from ..types import (
    AecResult,
    AsrResult,
    BssSource,
    CorrectionContext,
    DiarizationResult,
    VadFrame,
)


class BackendUnavailableError(RuntimeError):
    """Raised when an optional real-model dependency or runner is not configured."""


@runtime_checkable
class AecBackend(Protocol):
    def process(
        self,
        mic: np.ndarray,
        ref: Optional[np.ndarray],
        tts_active: bool,
        sample_rate: int,
    ) -> AecResult: ...

    def reset(self) -> None: ...


@runtime_checkable
class VadBackend(Protocol):
    def process_frame(
        self,
        frame: np.ndarray,
        start_sample: int,
        end_sample: int,
        echo_risk: bool,
    ) -> Optional[VadFrame]: ...

    def flush(self) -> List[VadFrame]: ...

    def reset(self) -> None: ...


@runtime_checkable
class DiarizationBackend(Protocol):
    def process_chunk(
        self,
        audio: np.ndarray,
        start_sample: int,
        is_final: bool = False,
    ) -> List[DiarizationResult]: ...

    def flush(self) -> List[DiarizationResult]: ...

    def reset(self) -> None: ...


@runtime_checkable
class VoiceprintBackend(Protocol):
    def extract(self, audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray: ...


@runtime_checkable
class TseBackend(Protocol):
    def extract(
        self,
        audio: np.ndarray,
        target_cue: np.ndarray,
        sample_rate: int = 16000,
    ) -> np.ndarray: ...


@runtime_checkable
class BssBackend(Protocol):
    def separate(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        max_sources: int = 2,
    ) -> List[BssSource]: ...


@runtime_checkable
class AsrBackend(Protocol):
    def transcribe(
        self,
        audio: np.ndarray,
        start_sample: int,
        end_sample: int,
        sample_rate: int = 16000,
    ) -> AsrResult: ...


@runtime_checkable
class TranscriptCorrector(Protocol):
    """Optional tail module applied to ASR text before input events are emitted."""

    def correct(self, text: str, context: CorrectionContext) -> str: ...


__all__ = [
    "AecBackend",
    "AsrBackend",
    "BackendUnavailableError",
    "BssBackend",
    "DiarizationBackend",
    "TranscriptCorrector",
    "TseBackend",
    "VadBackend",
    "VoiceprintBackend",
]
