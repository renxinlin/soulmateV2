"""Streaming NVIDIA Nemotron-3-Diarization adapter (Transformers API).

The adapter buffers incoming audio and follows the streaming chunk schedule
described by the model card:

* ``processor.set_streaming_mode(...)`` selects 0.32/0.64/1.04 s latency.
* First input: ``num_samples_first_audio_chunk`` samples.
* Next inputs: slices starting at ``processor.audio_chunk_start(mel_frame_idx)``
  with ``num_samples_per_audio_chunk`` samples.
* Final input: remaining audio with ``is_last_audio_chunk=True``.
* ``speaker_cache`` threads state across forward calls; outputs are
  ``logits`` shaped ``[1, T, 8]`` at 10 ms resolution (160 samples at 16 kHz).

The heavy dependencies are lazy-loaded. Tests inject a fake processor/model.
"""

from __future__ import annotations

import os
from typing import Any, List, Optional, Tuple

import numpy as np

from ..models import require_model_dir
from ..types import DiarizationResult
from .base import BackendUnavailableError

_STREAMING_LATENCY_MS = {
    "ultra_low_latency": 320.0,
    "very_low_latency": 640.0,
    "low_latency": 1040.0,
}


def _to_numpy(value: Any) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value.astype(np.float32, copy=False)
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value, dtype=np.float32)


def _to_probs(x: np.ndarray) -> np.ndarray:
    """Convert logits to probabilities unless already in [0, 1]."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.size == 0:
        return arr
    if float(arr.min()) >= 0.0 and float(arr.max()) <= 1.0:
        return arr
    out = 1.0 / (1.0 + np.exp(-np.clip(arr, -60.0, 60.0)))
    return out.astype(np.float32)


class NemotronDiarizationBackend:
    def __init__(
        self,
        model: Any = None,
        processor: Any = None,
        model_name: Optional[str] = None,
        device_map: str = "auto",
        streaming_mode: str = "ultra_low_latency",
        sample_rate: int = 16000,
        frame_ms: int = 10,
    ) -> None:
        if streaming_mode not in _STREAMING_LATENCY_MS:
            raise ValueError(
                "streaming_mode must be one of "
                f"{sorted(_STREAMING_LATENCY_MS)}, got {streaming_mode!r}"
            )
        if frame_ms <= 0:
            raise ValueError("frame_ms must be positive")
        self.streaming_mode = streaming_mode
        self.streaming_latency_ms = _STREAMING_LATENCY_MS[streaming_mode]
        self._model = model
        self._processor = processor
        self.model_name = model_name
        self.device_map = device_map
        self.sample_rate = sample_rate
        self.frame_hop_samples = frame_ms * sample_rate // 1000
        self._loaded = model is not None and processor is not None
        self._torch: Any = None
        if processor is not None and hasattr(processor, "set_streaming_mode"):
            processor.set_streaming_mode(streaming_mode)
        self.reset()

    # ---- lifecycle -------------------------------------------------------
    def reset(self) -> None:
        self._audio = np.zeros(0, dtype=np.float32)
        self._audio_start = 0
        self._audio_end = 0
        self._first_done = False
        self._mel_frame_idx = 0
        self._next_chunk_start = 0
        self._frame_cursor = 0
        self._speaker_cache: Any = None
        self._finalized = False

    def _ensure_loaded(self) -> None:
        if self._loaded and self._model is not None and self._processor is not None:
            return
        try:
            import torch  # type: ignore
            from transformers import (  # type: ignore
                AutoModelForAudioFrameClassification,
                AutoProcessor,
            )
        except Exception as exc:  # pragma: no cover - environment dependent
            raise BackendUnavailableError(
                "Nemotron diarization requires `transformers` (streaming "
                "support) and `torch`. Install with `pip install -U transformers "
                "accelerate torch` and run `python3 scripts/download_models.py` "
                "to populate <project>/models/diarization/nemotron-3-diarization."
            ) from exc
        model_ref = self.model_name
        try:  # pragma: no cover - model load dependent
            if self._processor is None:
                model_ref = model_ref or self._default_local_model()
                self._processor = AutoProcessor.from_pretrained(
                    model_ref, **self._local_only_kwargs(model_ref)
                )
            if self._model is None:
                model_ref = model_ref or self._default_local_model()
                self._model = AutoModelForAudioFrameClassification.from_pretrained(
                    model_ref,
                    device_map=self.device_map,
                    **self._local_only_kwargs(model_ref),
                )
            self._processor.set_streaming_mode(self.streaming_mode)
            self._torch = torch
            self._loaded = True
        except BackendUnavailableError:
            raise
        except Exception as exc:  # pragma: no cover
            raise BackendUnavailableError(
                f"failed to load Nemotron diarization model {model_ref!r}: {exc}"
            ) from exc

    def _default_local_model(self) -> str:
        try:
            path = str(require_model_dir("diarization"))
        except FileNotFoundError as exc:
            raise BackendUnavailableError(str(exc)) from exc
        self.model_name = path
        return path

    @staticmethod
    def _local_only_kwargs(model_ref: Optional[str]) -> dict:
        return {"local_files_only": True} if model_ref and os.path.isdir(model_ref) else {}

    # ---- audio buffer helpers -------------------------------------------
    def _append_audio(self, audio: np.ndarray, start_sample: int) -> None:
        if start_sample != self._audio_end:
            raise ValueError(
                "Nemotron diarization stream must be contiguous starting at 0: "
                f"expected start {self._audio_end}, got {start_sample}"
            )
        self._audio = np.concatenate([self._audio, audio])
        self._audio_end += int(audio.size)

    def _slice(self, start: int, end: int) -> np.ndarray:
        if end <= start:
            return np.zeros(0, dtype=np.float32)
        if start < self._audio_start or end > self._audio_end:
            raise RuntimeError(
                f"requested diarization audio [{start}, {end}) outside buffered "
                f"range [{self._audio_start}, {self._audio_end})"
            )
        lo = start - self._audio_start
        hi = end - self._audio_start
        return self._audio[lo:hi].copy()

    def _trim(self) -> None:
        keep_from = max(self._audio_start, min(self._next_chunk_start, self._audio_end))
        if keep_from > self._audio_start:
            self._audio = self._audio[keep_from - self._audio_start :].copy()
            self._audio_start = keep_from

    # ---- model calls -----------------------------------------------------
    def _forward(
        self, chunk: np.ndarray, is_first: bool, is_last: bool
    ) -> List[DiarizationResult]:
        assert self._processor is not None and self._model is not None
        kwargs = {}
        if is_last:
            kwargs["is_last_audio_chunk"] = True
        inputs = self._processor(
            chunk,
            sampling_rate=self.sample_rate,
            is_streaming=True,
            is_first_audio_chunk=is_first,
            **kwargs,
        )
        if self._torch is not None and hasattr(inputs, "to"):
            try:
                inputs = inputs.to(self._model.device, dtype=self._model.dtype)
            except Exception:
                pass
        if self._torch is not None:
            with self._torch.inference_mode():
                outputs = self._model(**inputs, speaker_cache=self._speaker_cache)
        else:
            outputs = self._model(**inputs, speaker_cache=self._speaker_cache)
        logits = getattr(outputs, "logits", None)
        if logits is None and isinstance(outputs, dict):
            logits = outputs.get("logits")
        self._speaker_cache = getattr(outputs, "speaker_cache", None)
        if logits is None:
            return []
        arr = _to_numpy(logits)
        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim != 2:
            raise ValueError(f"unexpected diarization logits shape {arr.shape}")
        probs = _to_probs(arr)
        n_frames = probs.shape[0]
        if n_frames <= 0:
            return []
        start_sample = self._frame_cursor * self.frame_hop_samples
        self._frame_cursor += n_frames
        return [
            DiarizationResult(
                start_sample=start_sample,
                frame_hop_samples=self.frame_hop_samples,
                probs=probs,
                is_final=bool(is_last),
            )
        ]

    # ---- streaming interface --------------------------------------------
    def process_chunk(
        self,
        audio: np.ndarray,
        start_sample: int,
        is_final: bool = False,
    ) -> List[DiarizationResult]:
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError("audio must be a non-empty 1-D array")
        if not np.all(np.isfinite(arr)):
            raise ValueError("audio contains non-finite samples")
        if self._finalized:
            raise RuntimeError("diarization stream already finalized")
        self._ensure_loaded()
        self._append_audio(arr, int(start_sample))
        results: List[DiarizationResult] = []
        results.extend(self._consume_ready_chunks())
        if is_final:
            results.extend(self._finalize())
        return results

    def _consume_ready_chunks(self) -> List[DiarizationResult]:
        assert self._processor is not None
        results: List[DiarizationResult] = []
        while not self._finalized:
            if not self._first_done:
                need_end = int(self._processor.num_samples_first_audio_chunk)
                if self._audio_start > 0 or self._audio_end < need_end:
                    break
                chunk = self._slice(0, need_end)
                results.extend(self._forward(chunk, is_first=True, is_last=False))
                self._first_done = True
                self._mel_frame_idx = int(self._processor.num_mel_frames_per_step)
                self._next_chunk_start = int(
                    self._processor.audio_chunk_start(self._mel_frame_idx)
                )
                self._trim()
            else:
                need_start = self._next_chunk_start
                need_end = need_start + int(
                    self._processor.num_samples_per_audio_chunk
                )
                if self._audio_start > need_start or self._audio_end < need_end:
                    break
                chunk = self._slice(need_start, need_end)
                results.extend(self._forward(chunk, is_first=False, is_last=False))
                self._mel_frame_idx += int(self._processor.num_mel_frames_per_step)
                self._next_chunk_start = int(
                    self._processor.audio_chunk_start(self._mel_frame_idx)
                )
                self._trim()
        return results

    def _finalize(self) -> List[DiarizationResult]:
        if self._finalized:
            return []
        self._finalized = True
        if self._audio_end <= self._audio_start and not self._first_done:
            return []
        assert self._processor is not None
        results: List[DiarizationResult] = []
        if not self._first_done:
            chunk = self._slice(0, self._audio_end)
            results.extend(self._forward(chunk, is_first=True, is_last=True))
            self._first_done = True
        else:
            start = self._next_chunk_start
            if start < self._audio_start:
                start = self._audio_start
            if start >= self._audio_end:
                chunk = np.zeros(0, dtype=np.float32)
            else:
                chunk = self._slice(start, self._audio_end)
            results.extend(self._forward(chunk, is_first=False, is_last=True))
        self._audio = np.zeros(0, dtype=np.float32)
        self._audio_start = self._audio_end
        return results

    def flush(self) -> List[DiarizationResult]:
        if self._finalized:
            return []
        return self._finalize()


__all__ = ["NemotronDiarizationBackend"]
