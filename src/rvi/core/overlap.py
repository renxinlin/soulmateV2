"""Utterance-local overlap routing helpers (no arbiter / no cross-utterance state)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from ..audio import rms
from ..types import TseTargetResult


# ---------------------------------------------------------------------------
# Active speakers / TSE references
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SpeakerRef:
    key: str
    slot: int
    speaker_id: Optional[str] = None
    track_id: Optional[str] = None
    voiceprint_confirmed: bool = False
    cue: Optional[np.ndarray] = None
    identity_confidence: float = 0.0
    active_ms: int = 0
    prob_sum: float = 0.0
    is_dominant: bool = False
    cue_source: str = "none"
    label: str = ""

    @property
    def display_id(self) -> str:
        if self.label:
            return self.label
        if self.speaker_id:
            return self.speaker_id
        return self.key

    @property
    def sort_key(self) -> tuple:
        return (
            0 if self.is_dominant else 1,
            -float(self.identity_confidence),
            -int(self.active_ms),
            -float(self.prob_sum),
            int(self.slot),
        )


@dataclass(frozen=True)
class ActiveSpeakerSet:
    speakers: Tuple[SpeakerRef, ...] = ()
    detected: int = 0
    dominant_slot: Optional[int] = None

    @property
    def known_count(self) -> int:
        return sum(1 for ref in self.speakers if ref.voiceprint_confirmed)

    def by_slot(self, slot: int) -> Optional[SpeakerRef]:
        for ref in self.speakers:
            if ref.slot == int(slot):
                return ref
        return None


# ---------------------------------------------------------------------------
# Residual construction
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ResidualBuildResult:
    residual: np.ndarray
    canceled_keys: Tuple[str, ...]
    skipped_keys: Tuple[str, ...]
    rms: float
    valid: bool
    reason: str  # ok | empty | too_short | invalid | no_tse


def audio_rms(audio: np.ndarray) -> float:
    return rms(audio)


def audio_active_ms(
    audio: np.ndarray,
    *,
    min_rms: float,
    sample_rate: int = 16000,
    frame_ms: int = 10,
) -> int:
    """Return active speech duration in ms using 10 ms frame energy."""

    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim != 1 or arr.size == 0:
        return 0
    frame = max(1, int(round(sample_rate * frame_ms / 1000.0)))
    n_frames = arr.size // frame
    if n_frames <= 0:
        return int(round(arr.size * 1000.0 / sample_rate)) if rms(arr) >= min_rms else 0
    trimmed = arr[: n_frames * frame].reshape(n_frames, frame)
    energies = np.sqrt(np.mean(trimmed.astype(np.float64) ** 2, axis=1))
    active = int(np.count_nonzero(energies >= min_rms))
    return active * int(frame_ms)


def _valid_signal(audio: object) -> Optional[np.ndarray]:
    if audio is None:
        return None
    try:
        arr = np.asarray(audio, dtype=np.float32)
    except Exception:
        return None
    if arr.ndim != 1 or arr.size == 0:
        return None
    if not np.all(np.isfinite(arr)):
        return None
    if float(np.linalg.norm(arr)) <= 1e-8:
        return None
    return arr


class ResidualBuilder:
    """Build ``clean_audio - sum(g_i * tse_i)`` in stable target order."""

    def __init__(
        self,
        *,
        min_score: float = 0.5,
        gain_mode: str = "unit",
        gain_min: float = 0.0,
        gain_max: float = 1.0,
        min_rms: float = 1e-3,
        min_ms: int = 100,
        sample_rate: int = 16000,
        frame_ms: int = 10,
    ) -> None:
        if gain_mode not in ("unit", "ls"):
            raise ValueError("gain_mode must be 'unit' or 'ls'")
        if not (0.0 <= min_score <= 1.0):
            raise ValueError("min_score must be in [0, 1]")
        if not (0.0 <= gain_min <= gain_max):
            raise ValueError("gain bounds must satisfy 0 <= min <= max")
        if min_rms < 0:
            raise ValueError("min_rms must be non-negative")
        if min_ms < 0:
            raise ValueError("min_ms must be non-negative")
        if sample_rate <= 0 or frame_ms <= 0:
            raise ValueError("sample_rate and frame_ms must be positive")
        self.min_score = float(min_score)
        self.gain_mode = gain_mode
        self.gain_min = float(gain_min)
        self.gain_max = float(gain_max)
        self.min_rms = float(min_rms)
        self.min_ms = int(min_ms)
        self.sample_rate = int(sample_rate)
        self.frame_ms = int(frame_ms)

    def build(
        self,
        clean_audio: np.ndarray,
        targets: Sequence[Tuple[str, TseTargetResult]],
    ) -> ResidualBuildResult:
        clean = np.asarray(clean_audio, dtype=np.float32)
        if clean.ndim != 1 or clean.size == 0 or not np.all(np.isfinite(clean)):
            return ResidualBuildResult(
                residual=np.zeros(0, dtype=np.float32),
                canceled_keys=(),
                skipped_keys=tuple(str(key) for key, _ in targets),
                rms=0.0,
                valid=False,
                reason="invalid",
            )

        residual = clean.astype(np.float32, copy=True)
        canceled: list[str] = []
        skipped: list[str] = []

        for key, result in targets:
            key_str = str(key)
            if not isinstance(result, TseTargetResult):
                skipped.append(key_str)
                continue
            if result.error is not None:
                skipped.append(key_str)
                continue
            audio = _valid_signal(result.audio)
            if audio is None or audio.size != clean.size:
                skipped.append(key_str)
                continue
            try:
                score = float(result.score)
            except Exception:
                score = 0.0
            if not np.isfinite(score) or score < self.min_score:
                skipped.append(key_str)
                continue

            gain: Optional[float] = None
            if result.cancel_gain is not None:
                try:
                    candidate = float(result.cancel_gain)
                except Exception:
                    candidate = float("nan")
                if np.isfinite(candidate):
                    gain = float(
                        np.clip(candidate, self.gain_min, self.gain_max)
                    )
            if gain is None:
                if self.gain_mode == "ls":
                    denom = float(np.dot(audio.astype(np.float64), audio.astype(np.float64)))
                    if denom <= 1e-12:
                        gain = 1.0
                    else:
                        num = float(
                            np.dot(
                                residual.astype(np.float64),
                                audio.astype(np.float64),
                            )
                        )
                        gain = float(
                            np.clip(num / denom, self.gain_min, self.gain_max)
                        )
                else:
                    gain = float(
                        np.clip(1.0, self.gain_min, self.gain_max)
                    )
            residual = (
                residual.astype(np.float64) - float(gain) * audio.astype(np.float64)
            ).astype(np.float32)
            canceled.append(key_str)

        if residual.ndim != 1 or residual.size != clean.size or not np.all(
            np.isfinite(residual)
        ):
            return ResidualBuildResult(
                residual=residual,
                canceled_keys=tuple(canceled),
                skipped_keys=tuple(skipped),
                rms=0.0,
                valid=False,
                reason="invalid",
            )

        res_rms = rms(residual)
        active_ms = audio_active_ms(
            residual,
            min_rms=self.min_rms,
            sample_rate=self.sample_rate,
            frame_ms=self.frame_ms,
        )
        if res_rms < self.min_rms:
            reason = "empty"
            valid = False
        elif active_ms < self.min_ms:
            reason = "too_short"
            valid = False
        elif not canceled:
            reason = "no_tse"
            valid = True
        else:
            reason = "ok"
            valid = True
        return ResidualBuildResult(
            residual=residual,
            canceled_keys=tuple(canceled),
            skipped_keys=tuple(skipped),
            rms=float(res_rms),
            valid=valid,
            reason=reason,
        )


__all__ = [
    "ActiveSpeakerSet",
    "ResidualBuildResult",
    "ResidualBuilder",
    "SpeakerRef",
    "audio_active_ms",
    "audio_rms",
]
