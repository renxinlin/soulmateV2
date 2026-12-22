"""Speaker track management: diarization slots -> stable session tracks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from ..types import IdentificationResult


@dataclass
class SpeakerTrack:
    track_id: str
    slot: int
    unknown_id: str
    first_seen_sample: int = 0
    last_seen_sample: int = 0
    speaker_id: Optional[str] = None
    identity_confidence: float = 0.0
    embedding: Optional[np.ndarray] = None
    embedding_count: int = 0
    clean_speech_samples: int = 0

    @property
    def label(self) -> str:
        return self.speaker_id if self.speaker_id else self.unknown_id

    @property
    def resolved(self) -> bool:
        return self.speaker_id is not None

    def add_embedding(self, embedding: np.ndarray, weight: int = 1) -> None:
        arr = np.asarray(embedding, dtype=np.float32)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError("embedding must be a non-empty 1-D array")
        if not np.all(np.isfinite(arr)):
            raise ValueError("embedding contains non-finite values")
        norm = float(np.linalg.norm(arr))
        if norm <= 1e-8:
            return
        unit = (arr / norm).astype(np.float32)
        if weight <= 0:
            return
        if self.embedding is None:
            self.embedding = unit
            self.embedding_count = int(weight)
            return
        if self.embedding.shape != unit.shape:
            raise ValueError(
                f"embedding dimension mismatch on track {self.track_id}: "
                f"{self.embedding.shape} vs {unit.shape}"
            )
        total = self.embedding_count + int(weight)
        merged = (
            self.embedding.astype(np.float64) * float(self.embedding_count)
            + unit.astype(np.float64) * float(weight)
        ) / float(total)
        mnorm = float(np.linalg.norm(merged))
        if mnorm > 1e-8:
            self.embedding = (merged / mnorm).astype(np.float32)
        self.embedding_count = total


class TrackManager:
    def __init__(self, max_speakers: int = 8) -> None:
        if not (1 <= max_speakers <= 8):
            raise ValueError("max_speakers must be in [1, 8]")
        self.max_speakers = max_speakers
        self._tracks: Dict[int, SpeakerTrack] = {}
        self._counter = 0

    def reset(self) -> None:
        self._tracks.clear()
        self._counter = 0

    def get_or_create(self, slot: int, at_sample: int = 0) -> SpeakerTrack:
        slot = int(slot)
        if not (0 <= slot < self.max_speakers):
            raise ValueError(f"slot {slot} out of range [0, {self.max_speakers})")
        track = self._tracks.get(slot)
        if track is not None:
            return track
        self._counter += 1
        track = SpeakerTrack(
            track_id=f"track_{self._counter}",
            slot=slot,
            unknown_id=f"unknown_{self._counter}",
            first_seen_sample=int(at_sample),
            last_seen_sample=int(at_sample),
        )
        self._tracks[slot] = track
        return track

    def get(self, slot: int) -> Optional[SpeakerTrack]:
        return self._tracks.get(int(slot))

    def touch(self, slot: int, at_sample: int) -> Optional[SpeakerTrack]:
        track = self._tracks.get(int(slot))
        if track is None:
            return None
        at = int(at_sample)
        if track.first_seen_sample == 0 or at < track.first_seen_sample:
            if track.first_seen_sample == 0 and track.last_seen_sample == 0:
                track.first_seen_sample = at
        if at > track.last_seen_sample:
            track.last_seen_sample = at
        return track

    def add_clean_speech(self, slot: int, samples: int) -> None:
        track = self._tracks.get(int(slot))
        if track is None:
            return
        if samples > 0:
            track.clean_speech_samples += int(samples)

    def add_evidence(
        self,
        slot: int,
        embedding: np.ndarray,
        identification: Optional[IdentificationResult] = None,
    ) -> SpeakerTrack:
        track = self.get_or_create(slot)
        track.add_embedding(embedding)
        if identification is not None and identification.matched and identification.speaker_id:
            # Hysteresis: only overwrite on a confident match; failed evidence
            # never clears an already resolved identity.
            track.speaker_id = identification.speaker_id
            track.identity_confidence = float(identification.score)
        return track

    def tracks(self) -> List[SpeakerTrack]:
        return [self._tracks[k] for k in sorted(self._tracks)]

    def __len__(self) -> int:
        return len(self._tracks)


__all__ = ["SpeakerTrack", "TrackManager"]
