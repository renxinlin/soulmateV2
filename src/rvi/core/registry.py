"""Voiceprint enrollment registry with cosine identification and JSON storage."""

from __future__ import annotations

import json
import os
import tempfile
import threading
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..audio import rms
from ..backends.base import VoiceprintBackend
from ..types import IdentificationResult, VoiceProfile


class EnrollmentRejected(ValueError):
    """Raised when enrollment audio fails a quality gate."""

    def __init__(self, reason: str, message: Optional[str] = None) -> None:
        self.reason = reason
        super().__init__(message or reason)


def _normalize(vec: np.ndarray) -> Optional[np.ndarray]:
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim != 1 or arr.size == 0:
        return None
    if not np.all(np.isfinite(arr)):
        return None
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-8:
        return None
    return (arr / norm).astype(np.float32)


def _profile_templates(profile: VoiceProfile) -> Tuple[np.ndarray, ...]:
    if profile.embeddings:
        return tuple(profile.embeddings)
    return (profile.embedding,)


class VoiceprintRegistry:
    def __init__(
        self,
        backend: Optional[VoiceprintBackend] = None,
        sample_rate: int = 16000,
        min_enroll_ms: int = 1500,
        min_rms: float = 1e-4,
        min_score: float = 0.70,
        min_margin: float = 0.08,
    ) -> None:
        if min_enroll_ms <= 0:
            raise ValueError("min_enroll_ms must be positive")
        if min_rms < 0:
            raise ValueError("min_rms must be non-negative")
        if not (0.0 < min_score <= 1.0):
            raise ValueError("min_score must be in (0, 1]")
        if not (0.0 <= min_margin < 1.0):
            raise ValueError("min_margin must be in [0, 1)")
        self.backend = backend
        self.sample_rate = sample_rate
        self.min_enroll_samples = int(min_enroll_ms * sample_rate // 1000)
        if self.min_enroll_samples <= 0:
            self.min_enroll_samples = 1
        self.min_rms = float(min_rms)
        self.min_score = float(min_score)
        self.min_margin = float(min_margin)
        self._profiles: Dict[str, VoiceProfile] = {}
        self._lock = threading.RLock()

    # ---- enrollment ------------------------------------------------------
    def enroll(
        self,
        speaker_id: str,
        audio: np.ndarray,
        echo_active: bool = False,
        overlap: bool = False,
    ) -> VoiceProfile:
        if not isinstance(speaker_id, str) or not speaker_id.strip():
            raise ValueError("speaker_id must be a non-empty string")
        speaker_id = speaker_id.strip()
        if echo_active:
            raise EnrollmentRejected("echo_active", "echo-risky audio cannot be enrolled")
        if overlap:
            raise EnrollmentRejected("overlap", "overlapping speech cannot be enrolled")
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim != 1:
            raise ValueError("enrollment audio must be mono 1-D")
        if arr.size < self.min_enroll_samples:
            raise EnrollmentRejected(
                "too_short",
                f"enrollment audio {arr.size} samples < minimum {self.min_enroll_samples}",
            )
        if not np.all(np.isfinite(arr)):
            raise EnrollmentRejected("invalid_audio", "enrollment audio has non-finite samples")
        if rms(arr) < self.min_rms:
            raise EnrollmentRejected(
                "low_rms", f"enrollment audio RMS below {self.min_rms}"
            )
        if self.backend is None:
            raise EnrollmentRejected(
                "no_backend", "voiceprint backend is not configured"
            )
        embedding = self.backend.extract(arr, self.sample_rate)
        unit = _normalize(embedding)
        if unit is None:
            raise EnrollmentRejected(
                "invalid_embedding", "voiceprint backend returned an invalid embedding"
            )
        with self._lock:
            existing = self._profiles.get(speaker_id)
            if existing is None:
                templates = (unit,)
                profile = VoiceProfile(
                    speaker_id=speaker_id,
                    embedding=unit,
                    count=1,
                    embeddings=templates,
                )
                self._profiles[speaker_id] = profile
                return VoiceProfile(
                    speaker_id=speaker_id,
                    embedding=unit.copy(),
                    count=1,
                    embeddings=(unit.copy(),),
                )
            if existing.embedding.shape != unit.shape:
                raise ValueError(
                    "embedding dimension mismatch for speaker "
                    f"{speaker_id!r}: {existing.embedding.shape} vs {unit.shape}"
                )
            existing_templates = _profile_templates(existing)
            for template in existing_templates:
                if template.shape != unit.shape:
                    raise ValueError(
                        "embedding dimension mismatch for speaker "
                        f"{speaker_id!r}: {template.shape} vs {unit.shape}"
                    )
            total = int(existing.count) + 1
            merged = (
                existing.embedding.astype(np.float64) * float(existing.count)
                + unit.astype(np.float64)
            ) / float(total)
            merged_unit = _normalize(merged.astype(np.float32))
            if merged_unit is None:
                merged_unit = unit
            templates = tuple(
                t.copy() for t in (*existing_templates, unit)
            )
            profile = VoiceProfile(
                speaker_id=speaker_id,
                embedding=merged_unit,
                count=total,
                embeddings=templates,
            )
            self._profiles[speaker_id] = profile
            return VoiceProfile(
                speaker_id=speaker_id,
                embedding=merged_unit.copy(),
                count=total,
                embeddings=tuple(t.copy() for t in templates),
            )

    # ---- identification --------------------------------------------------
    def identify(self, embedding: np.ndarray) -> IdentificationResult:
        unit = _normalize(embedding)
        if unit is None:
            return IdentificationResult(None, 0.0, 0.0, 0.0, False)
        with self._lock:
            profiles = list(self._profiles.values())
        if not profiles:
            return IdentificationResult(None, 0.0, 0.0, 0.0, False)
        scored: List[Tuple[float, str]] = []
        for profile in profiles:
            templates = _profile_templates(profile)
            for template in templates:
                if template.shape != unit.shape:
                    raise ValueError(
                        "embedding dimension mismatch with profile "
                        f"{profile.speaker_id!r}: {unit.shape} vs {template.shape}"
                    )
            score = max(float(np.dot(template, unit)) for template in templates)
            scored.append((score, profile.speaker_id))
        scored.sort(key=lambda item: (-item[0], item[1]))
        top_score, top_id = scored[0]
        second_score = scored[1][0] if len(scored) > 1 else 0.0
        margin = float(top_score - second_score)
        matched = bool(
            top_score >= self.min_score and margin >= self.min_margin
        )
        return IdentificationResult(
            speaker_id=top_id if matched else None,
            score=float(top_score),
            second_score=float(second_score),
            margin=margin,
            matched=matched,
        )

    # ---- profile access --------------------------------------------------
    def cue_for(
        self, speaker_id: str, query: Optional[np.ndarray] = None
    ) -> Optional[np.ndarray]:
        """Return the enrolled template best matching ``query`` for TSE cueing.

        When ``query`` is unavailable or incompatible, the first enrolled
        template is returned so a registered speaker can still drive TSE.
        """
        with self._lock:
            profile = self._profiles.get(speaker_id)
            if profile is None:
                return None
            templates = tuple(t.copy() for t in _profile_templates(profile))
        if not templates:
            return None
        query_unit = _normalize(query) if query is not None else None
        if query_unit is not None and query_unit.shape == templates[0].shape:
            best_idx = max(
                range(len(templates)),
                key=lambda idx: float(np.dot(templates[idx], query_unit)),
            )
            return templates[best_idx]
        return templates[0]

    def get(self, speaker_id: str) -> Optional[VoiceProfile]:
        with self._lock:
            profile = self._profiles.get(speaker_id)
            if profile is None:
                return None
            return VoiceProfile(
                speaker_id=profile.speaker_id,
                embedding=profile.embedding.copy(),
                count=profile.count,
                embeddings=tuple(t.copy() for t in profile.embeddings),
            )

    def remove(self, speaker_id: str) -> bool:
        with self._lock:
            return self._profiles.pop(speaker_id, None) is not None

    def clear(self) -> None:
        with self._lock:
            self._profiles.clear()

    def list(self) -> List[VoiceProfile]:
        with self._lock:
            profiles = sorted(self._profiles.values(), key=lambda p: p.speaker_id)
            return [
                VoiceProfile(
                    speaker_id=p.speaker_id,
                    embedding=p.embedding.copy(),
                    count=p.count,
                    embeddings=tuple(t.copy() for t in p.embeddings),
                )
                for p in profiles
            ]

    def speaker_ids(self) -> List[str]:
        with self._lock:
            return sorted(self._profiles)

    def __len__(self) -> int:
        with self._lock:
            return len(self._profiles)

    def __contains__(self, speaker_id: object) -> bool:
        with self._lock:
            return speaker_id in self._profiles

    # ---- persistence -----------------------------------------------------
    def save(self, path: str) -> str:
        target = os.path.abspath(path)
        parent = os.path.dirname(target) or "."
        os.makedirs(parent, exist_ok=True)
        with self._lock:
            payload: Dict[str, Any] = {
                "version": 2,
                "sample_rate": self.sample_rate,
                "profiles": [
                    {
                        "speaker_id": p.speaker_id,
                        "embedding": [float(x) for x in p.embedding.tolist()],
                        "embeddings": [
                            [float(x) for x in t.tolist()]
                            for t in _profile_templates(p)
                        ],
                        "count": int(p.count),
                    }
                    for p in sorted(self._profiles.values(), key=lambda x: x.speaker_id)
                ],
            }
        fd, tmp_path = tempfile.mkstemp(prefix=".voiceprints-", suffix=".tmp", dir=parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False, indent=2)
                fh.flush()
                os.fsync(fh.fileno())
            os.chmod(tmp_path, 0o600)
            os.replace(tmp_path, target)
            os.chmod(target, 0o600)
        except Exception:
            try:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
            finally:
                raise
        return target

    def load(self, path: str, replace: bool = True) -> "VoiceprintRegistry":
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict) or not isinstance(data.get("profiles"), list):
            raise ValueError("invalid voiceprint registry file format")
        loaded: Dict[str, VoiceProfile] = {}
        for item in data["profiles"]:
            if not isinstance(item, dict):
                raise ValueError("invalid profile entry")
            speaker_id = item.get("speaker_id")
            if not isinstance(speaker_id, str) or not speaker_id.strip():
                raise ValueError("profile entry missing speaker_id")
            speaker_id = speaker_id.strip()
            unit = _normalize(np.asarray(item.get("embedding"), dtype=np.float32))
            if unit is None:
                raise ValueError(f"invalid embedding for profile {speaker_id!r}")
            raw_templates = item.get("embeddings")
            if raw_templates is None:
                templates: Tuple[np.ndarray, ...] = (unit,)
            else:
                if not isinstance(raw_templates, list) or not raw_templates:
                    raise ValueError(
                        f"invalid embeddings for profile {speaker_id!r}"
                    )
                parsed: List[np.ndarray] = []
                for raw_template in raw_templates:
                    template = _normalize(
                        np.asarray(raw_template, dtype=np.float32)
                    )
                    if template is None or template.shape != unit.shape:
                        raise ValueError(
                            f"invalid embeddings for profile {speaker_id!r}"
                        )
                    parsed.append(template)
                templates = tuple(parsed)
            count = int(item.get("count", 1))
            if count < 1:
                raise ValueError(f"invalid count for profile {speaker_id!r}")
            loaded[speaker_id] = VoiceProfile(
                speaker_id=speaker_id,
                embedding=unit,
                count=count,
                embeddings=templates,
            )
        with self._lock:
            if replace:
                self._profiles = loaded
            else:
                for speaker_id, profile in loaded.items():
                    existing = self._profiles.get(speaker_id)
                    if existing is None:
                        self._profiles[speaker_id] = profile
                    else:
                        if existing.embedding.shape != profile.embedding.shape:
                            raise ValueError(
                                f"embedding dimension mismatch while merging {speaker_id!r}"
                            )
                        existing_templates = _profile_templates(existing)
                        loaded_templates = _profile_templates(profile)
                        for template in (*existing_templates, *loaded_templates):
                            if template.shape != existing.embedding.shape:
                                raise ValueError(
                                    f"embedding dimension mismatch while merging {speaker_id!r}"
                                )
                        total = existing.count + profile.count
                        merged = (
                            existing.embedding * existing.count
                            + profile.embedding * profile.count
                        ) / float(total)
                        unit = _normalize(merged)
                        if unit is None:
                            unit = profile.embedding
                        templates = tuple(
                            t.copy()
                            for t in (*existing_templates, *loaded_templates)
                        )
                        self._profiles[speaker_id] = VoiceProfile(
                            speaker_id=speaker_id,
                            embedding=unit,
                            count=total,
                            embeddings=templates,
                        )
        return self

    @classmethod
    def from_file(
        cls,
        path: str,
        backend: Optional[VoiceprintBackend] = None,
        **kwargs: Any,
    ) -> "VoiceprintRegistry":
        registry = cls(backend=backend, **kwargs)
        return registry.load(path, replace=True)


__all__ = ["EnrollmentRejected", "VoiceprintRegistry"]
