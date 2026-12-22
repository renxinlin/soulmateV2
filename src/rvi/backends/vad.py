"""CPU simulation VAD backend."""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from ..audio import rms
from ..types import VadFrame


class EnergyVadBackend:
    """RMS-energy VAD with an adaptive noise floor and echo suppression."""

    def __init__(
        self,
        min_threshold: float = 0.01,
        noise_multiplier: float = 3.0,
        initial_noise_floor: float = 0.003,
        floor_alpha: float = 0.05,
    ) -> None:
        if min_threshold <= 0:
            raise ValueError("min_threshold must be positive")
        if noise_multiplier <= 0:
            raise ValueError("noise_multiplier must be positive")
        if initial_noise_floor < 0:
            raise ValueError("initial_noise_floor must be non-negative")
        if not (0.0 < floor_alpha <= 1.0):
            raise ValueError("floor_alpha must be in (0, 1]")
        self.min_threshold = float(min_threshold)
        self.noise_multiplier = float(noise_multiplier)
        self.initial_noise_floor = float(initial_noise_floor)
        self.floor_alpha = float(floor_alpha)
        self.noise_floor = self.initial_noise_floor

    def reset(self) -> None:
        self.noise_floor = self.initial_noise_floor

    def process_frame(
        self,
        frame: np.ndarray,
        start_sample: int,
        end_sample: int,
        echo_risk: bool,
    ) -> Optional[VadFrame]:
        arr = np.asarray(frame, dtype=np.float32)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError("frame must be a non-empty 1-D array")
        level = rms(arr)
        threshold = max(self.min_threshold, self.noise_floor * self.noise_multiplier)
        if level < threshold and not echo_risk:
            self.noise_floor = (
                (1.0 - self.floor_alpha) * self.noise_floor
                + self.floor_alpha * level
            )
        raw_speech = level >= threshold
        is_speech = bool(raw_speech)
        ratio = level / threshold if threshold > 0 else 0.0
        probability = float(np.clip(ratio - 0.5, 0.0, 1.0))
        if echo_risk:
            # VAD still reports raw speech so the engine can count gated
            # frames; the engine itself applies the echo gate.
            probability *= 0.0
        return VadFrame(
            start_sample=int(start_sample),
            end_sample=int(end_sample),
            is_speech=is_speech,
            probability=probability,
        )

    def flush(self) -> List[VadFrame]:
        return []


__all__ = ["EnergyVadBackend"]
