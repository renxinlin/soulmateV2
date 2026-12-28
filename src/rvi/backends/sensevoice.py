"""SenseVoiceSmall (FunASR) ASR adapter.

SenseVoiceSmall is used as a segment-level final ASR backend: the engine only
calls it on finalized utterances. The adapter is lazy-loaded and accepts
injected ``model``/``postprocess`` callables so the parsing contract can be
tested without FunASR or PyTorch installed.
"""

from __future__ import annotations

import re
from typing import Any, Callable, List, Optional, Tuple

import numpy as np

from ..models import require_model_dir
from ..types import AsrResult
from .base import BackendUnavailableError

_TAG_RE = re.compile(r"<\|([^|]+)\|>")
_LANGUAGE_TAGS = {"zh", "en", "ja", "ko", "yue"}
_EMOTION_TAGS = {
    "neutral",
    "happy",
    "sad",
    "angry",
    "fearful",
    "disgusted",
    "surprised",
    "emo_unknown",
}
_IGNORED_TAGS = {"withitn", "woitn", "nospeech", "auto"}


def parse_sensevoice_raw(raw: str) -> Tuple[str, str, Tuple[str, ...]]:
    """Extract ``(language, emotion, events)`` from raw SenseVoice tags."""
    language = ""
    emotion = ""
    events: List[str] = []
    for match in _TAG_RE.finditer(raw or ""):
        tag = match.group(1).strip()
        low = tag.lower()
        if low in _LANGUAGE_TAGS:
            if not language:
                language = low
        elif low in _EMOTION_TAGS:
            if not emotion:
                emotion = low
        elif low in _IGNORED_TAGS:
            continue
        elif tag:
            if low not in events:
                events.append(low)
    return language, emotion, tuple(events)


def _strip_tags(raw: str) -> str:
    return _TAG_RE.sub("", raw or "").strip()


class SenseVoiceAsrBackend:
    def __init__(
        self,
        model: Any = None,
        postprocess: Optional[Callable[[str], str]] = None,
        model_name: Optional[str] = None,
        device: str = "cpu",
        language: str = "auto",
        use_itn: bool = True,
        batch_size_s: int = 60,
        sample_rate: int = 16000,
        rtf_avg_log_enabled: bool = False,
    ) -> None:
        if batch_size_s <= 0:
            raise ValueError("batch_size_s must be positive")
        self._model = model
        self._postprocess = postprocess
        self._model_name = model_name
        self._device = device
        self.language = language
        self.use_itn = bool(use_itn)
        self.batch_size_s = int(batch_size_s)
        self.sample_rate = sample_rate
        self.rtf_avg_log_enabled = bool(rtf_avg_log_enabled)
        self._loaded = model is not None

    def _ensure_loaded(self) -> None:
        if self._loaded and self._model is not None:
            return
        try:
            from funasr import AutoModel  # type: ignore
        except Exception as exc:  # pragma: no cover - environment dependent
            raise BackendUnavailableError(
                "FunASR is not installed; install with `pip install funasr torch "
                "torchaudio` and run `python3 scripts/download_models.py` to "
                "populate <project>/models/asr/sensevoice-small."
            ) from exc
        model_ref = self._model_name
        if model_ref is None:
            try:
                model_ref = str(require_model_dir("asr"))
            except FileNotFoundError as exc:
                raise BackendUnavailableError(str(exc)) from exc
            self._model_name = model_ref
        try:  # pragma: no cover - model environment dependent
            self._model = AutoModel(
                model=model_ref,
                device=self._device,
                disable_update=True,
                disable_pbar=not self.rtf_avg_log_enabled,
            )
            self._loaded = True
        except Exception as exc:  # pragma: no cover
            raise BackendUnavailableError(
                f"failed to load SenseVoice model {model_ref!r}: {exc}"
            ) from exc

    def _ensure_postprocess(self) -> Callable[[str], str]:
        if self._postprocess is not None:
            return self._postprocess
        try:
            from funasr.utils.postprocess_utils import (  # type: ignore
                rich_transcription_postprocess,
            )

            self._postprocess = rich_transcription_postprocess
            return self._postprocess
        except Exception:
            # Fallback keeps tags stripped even without FunASR installed.
            self._postprocess = _strip_tags
            return self._postprocess

    @staticmethod
    def _extract_text(result: Any) -> str:
        first = result
        if isinstance(result, (list, tuple)):
            if not result:
                return ""
            first = result[0]
        if isinstance(first, dict):
            return str(first.get("text", ""))
        if isinstance(first, str):
            return first
        return str(getattr(first, "text", ""))

    def transcribe(
        self,
        audio: np.ndarray,
        start_sample: int,
        end_sample: int,
        sample_rate: int = 16000,
    ) -> AsrResult:
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError("audio must be a non-empty 1-D array")
        if not np.all(np.isfinite(arr)):
            raise ValueError("audio contains non-finite samples")
        if sample_rate != self.sample_rate:
            raise ValueError(f"expected sample_rate={self.sample_rate}")
        self._ensure_loaded()
        assert self._model is not None
        result = self._model.generate(
            input=arr,
            language=self.language,
            use_itn=self.use_itn,
            batch_size_s=self.batch_size_s,
        )
        raw = self._extract_text(result)
        language, emotion, events = parse_sensevoice_raw(raw)
        postprocess = self._ensure_postprocess()
        try:
            cleaned = postprocess(raw)
        except Exception:
            cleaned = _strip_tags(raw)
        return AsrResult(
            text=str(cleaned).strip(),
            language=language,
            emotion=emotion,
            events=events,
        )


__all__ = ["SenseVoiceAsrBackend", "parse_sensevoice_raw"]
