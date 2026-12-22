"""WeSep Online BSRNN target-speaker-extraction adapter.

The upstream WeSep repository marks Online BSRNN as a research preview. This
adapter intentionally only validates the engine-facing contract and delegates
inference to an externally provided streaming runner.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from .base import BackendUnavailableError


class WesepOnlineBsrnnBackend:
    def __init__(
        self,
        runner: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
        sample_rate: int = 16000,
    ) -> None:
        self._runner = runner
        self.sample_rate = sample_rate

    def extract(
        self,
        audio: np.ndarray,
        target_cue: np.ndarray,
        sample_rate: int = 16000,
    ) -> np.ndarray:
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError("audio must be a non-empty 1-D array")
        if not np.all(np.isfinite(arr)):
            raise ValueError("audio contains non-finite samples")
        cue = np.asarray(target_cue, dtype=np.float32)
        if cue.ndim != 1 or cue.size == 0:
            raise ValueError("target_cue must be a non-empty 1-D array")
        if not np.all(np.isfinite(cue)):
            raise ValueError("target_cue contains non-finite values")
        if float(np.linalg.norm(cue)) <= 1e-8:
            raise ValueError("target_cue has near-zero norm")
        if sample_rate != self.sample_rate:
            raise ValueError(f"expected sample_rate={self.sample_rate}")
        if self._runner is None:
            raise BackendUnavailableError(
                "WeSep Online BSRNN runner is not configured. Export the "
                "streaming model and pass a callable `runner(audio, cue) -> "
                "np.ndarray`; upstream is a research preview."
            )
        out = self._runner(arr.copy(), cue.copy())
        result = np.asarray(out, dtype=np.float32)
        if result.ndim != 1 or result.shape != arr.shape:
            raise ValueError(
                "WeSep runner must return a 1-D array with the same length as input"
            )
        if not np.all(np.isfinite(result)):
            raise ValueError("WeSep runner returned non-finite samples")
        return result


__all__ = ["WesepOnlineBsrnnBackend"]
