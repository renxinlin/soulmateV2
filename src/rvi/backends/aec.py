"""Acoustic echo cancellation backends."""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..types import AecResult

_SILENCE_RMS = 1e-6


class LoopbackAec:
    """Deterministic simulation AEC with least-squares echo subtraction.

    * ``ref is None``: no reference signal. When ``tts_active`` is true the
      result is flagged as echo risk (the engine applies half-duplex gating).
    * ``ref is not None``: estimate a non-negative coupling gain and subtract
      ``gain * ref``. ``echo_active`` is true when the microphone signal is
      strongly correlated with the reference (residual echo risk). A loud
      near-end talker reduces the correlation, allowing barge-in through.
    """

    def __init__(
        self,
        corr_threshold: float = 0.6,
        max_gain: float = 4.0,
        erle_cap_db: float = 40.0,
        silence_rms: float = _SILENCE_RMS,
    ) -> None:
        if not (0.0 < corr_threshold <= 1.0):
            raise ValueError("corr_threshold must be in (0, 1]")
        if max_gain <= 0:
            raise ValueError("max_gain must be positive")
        self.corr_threshold = corr_threshold
        self.max_gain = max_gain
        self.erle_cap_db = erle_cap_db
        self.silence_rms = silence_rms

    def process(
        self,
        mic: np.ndarray,
        ref: Optional[np.ndarray],
        tts_active: bool,
        sample_rate: int,
    ) -> AecResult:
        mic_arr = np.asarray(mic, dtype=np.float32)
        if mic_arr.ndim != 1 or mic_arr.size == 0:
            raise ValueError("mic must be a non-empty 1-D array")
        if not np.all(np.isfinite(mic_arr)):
            raise ValueError("mic contains non-finite samples")
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        clean_copy = np.array(mic_arr, dtype=np.float32, copy=True)

        if ref is None:
            active = bool(tts_active)
            return AecResult(
                clean=clean_copy,
                echo_active=active,
                echo_probability=1.0 if active else 0.0,
                erle_db=0.0,
            )

        ref_arr = np.asarray(ref, dtype=np.float32)
        if ref_arr.ndim != 1 or ref_arr.shape != mic_arr.shape:
            raise ValueError("ref must be 1-D and have the same length as mic")
        if not np.all(np.isfinite(ref_arr)):
            raise ValueError("ref contains non-finite samples")

        mic64 = mic_arr.astype(np.float64)
        ref64 = ref_arr.astype(np.float64)
        ref_rms = float(np.sqrt(np.mean(ref64 * ref64))) if ref64.size else 0.0
        mic_rms = float(np.sqrt(np.mean(mic64 * mic64))) if mic64.size else 0.0

        if ref_rms < self.silence_rms:
            # No actual playback reference: nothing to cancel.
            return AecResult(
                clean=clean_copy,
                echo_active=False,
                echo_probability=0.0,
                erle_db=0.0,
            )

        ref_energy = float(np.dot(ref64, ref64))
        mic_energy = float(np.dot(mic64, mic64))
        if mic_energy < self.silence_rms * self.silence_rms * mic64.size:
            gain = 0.0
            corr = 0.0
        else:
            raw_gain = float(np.dot(mic64, ref64)) / max(ref_energy, 1e-18)
            gain = float(np.clip(raw_gain, 0.0, self.max_gain))
            corr = float(np.dot(mic64, ref64)) / float(
                np.sqrt(max(mic_energy * ref_energy, 1e-18))
            )
            corr = float(np.clip(corr, 0.0, 1.0))

        residual = mic64 - gain * ref64
        residual_energy = float(np.dot(residual, residual))
        if mic_energy > 1e-18:
            if residual_energy <= 1e-18:
                erle_db = float(self.erle_cap_db)
            else:
                erle_db = 10.0 * float(
                    np.log10(max(mic_energy / residual_energy, 1.0))
                )
                erle_db = float(min(erle_db, self.erle_cap_db))
        else:
            erle_db = 0.0

        # Echo is considered active when a significant reference-coupled
        # component is present after cancellation. With a dominant near-end
        # talker the correlation (and hence explained energy) is low.
        echo_active = bool(corr >= self.corr_threshold and gain > 1e-4 and mic_rms > 0.0)
        return AecResult(
            clean=residual.astype(np.float32),
            echo_active=echo_active,
            echo_probability=float(corr),
            erle_db=float(erle_db),
        )

    def reset(self) -> None:
        return None


__all__ = ["LoopbackAec"]
