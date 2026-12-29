"""MossFormer2 blind source separation adapter (async fallback backend)."""

from __future__ import annotations

from typing import Any, Callable, List, Optional, Sequence

import numpy as np

from ..types import BssCapability, BssSource
from .base import BackendUnavailableError
from .mossformer2_runner import MossFormer2LocalRunner


class MossFormer2BssBackend:
    def __init__(
        self,
        runner: Optional[Callable[[np.ndarray], Sequence[Any]]] = None,
        sample_rate: int = 16000,
        model_dir: Optional[str] = None,
    ) -> None:
        self._runner = runner
        self._model_dir = model_dir
        self.sample_rate = sample_rate
        if runner is None:
            try:
                self._runner = MossFormer2LocalRunner(model_dir=model_dir)
            except BackendUnavailableError:
                # Keep the backend constructible so the engine can fall back;
                # separate() reports the detailed unavailable error.
                self._runner = None

    def capability(self) -> BssCapability:
        runner = self._runner
        if runner is None:
            try:
                runner = MossFormer2LocalRunner(model_dir=self._model_dir)
            except BackendUnavailableError:
                runner = None
        num_spks = getattr(runner, "num_spks", 2)
        try:
            max_sources = int(num_spks)
        except (TypeError, ValueError):
            max_sources = 2
        if max_sources < 1:
            max_sources = 2
        return BssCapability(max_sources=max_sources)

    def separate(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        max_sources: int = 2,
    ) -> List[BssSource]:
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError("audio must be a non-empty 1-D array")
        if not np.all(np.isfinite(arr)):
            raise ValueError("audio contains non-finite samples")
        if sample_rate != self.sample_rate:
            raise ValueError(f"expected sample_rate={self.sample_rate}")
        if max_sources < 1:
            raise ValueError("max_sources must be positive")
        if self._runner is None:
            location = self._model_dir or "<project>/models/bss/mossformer2-ss-16k"
            raise BackendUnavailableError(
                "MossFormer2 BSS local model is not available at "
                f"{location}. Run `python3 scripts/download_models.py` to "
                "populate <project>/models (or set RVI_MODELS_DIR), or pass a "
                "callable `runner(audio) -> list[np.ndarray | BssSource]`; the "
                "public MossFormer2 weights are non-causal and run asynchronously."
            )
        raw_sources = self._runner(arr.copy())
        if raw_sources is None:
            raise ValueError("MossFormer2 runner returned None")
        if isinstance(raw_sources, (np.ndarray, BssSource)):
            raw_sources = [raw_sources]
        sources: List[BssSource] = []
        for item in list(raw_sources)[:max_sources]:
            if isinstance(item, BssSource):
                sos = np.asarray(item.audio, dtype=np.float32)
                conf = float(item.confidence)
            else:
                sos = np.asarray(item, dtype=np.float32)
                conf = 1.0
            if sos.ndim != 1 or sos.size == 0:
                raise ValueError("each BSS source must be a non-empty 1-D array")
            if not np.all(np.isfinite(sos)):
                raise ValueError("BSS source contains non-finite samples")
            sources.append(BssSource(audio=sos.copy(), confidence=conf))
        return sources


__all__ = ["MossFormer2BssBackend"]
