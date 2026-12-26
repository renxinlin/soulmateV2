"""Persistence helpers for voiceprint enrolment and TSE reference audio.

Reference audio files are biometric data and must stay outside the repository
(``artifacts/voiceprint_refs`` is gitignored) with ``0600`` permissions.
Multiple templates per speaker are stored as numbered WAV files; the legacy
single-file layout ``<safe_speaker>.wav`` remains readable for template 0.
"""

from __future__ import annotations

import hashlib
import math
import os
import tempfile
from pathlib import Path
from typing import List, Optional, Union

import numpy as np

PathLike = Union[str, os.PathLike]


def safe_speaker_name(speaker_id: str) -> str:
    cleaned = "".join(
        ch if (ch.isalnum() or ch in "-_.") else "_" for ch in str(speaker_id).strip()
    )
    return cleaned or "speaker"


def speaker_reference_stem(speaker_id: str) -> str:
    normalized = str(speaker_id).strip()
    digest = hashlib.sha1(normalized.encode("utf-8")).hexdigest()[:10]
    return f"{safe_speaker_name(normalized)}__{digest}"


def reference_path(
    reference_dir: PathLike, speaker_id: str, template_index: int
) -> Path:
    idx = int(template_index)
    if idx < 0:
        raise ValueError("template_index must be non-negative")
    return Path(reference_dir) / f"{speaker_reference_stem(speaker_id)}__{idx:03d}.wav"


def legacy_reference_path(reference_dir: PathLike, speaker_id: str) -> Path:
    return Path(reference_dir) / f"{safe_speaker_name(speaker_id)}.wav"


def resolve_reference_paths(
    reference_dir: PathLike, speaker_id: str, template_count: int
) -> List[Optional[Path]]:
    """Return existing reference files for each template index (or None)."""
    resolved: List[Optional[Path]] = []
    for idx in range(max(0, int(template_count))):
        path = reference_path(reference_dir, speaker_id, idx)
        if not path.is_file() and idx == 0:
            legacy = legacy_reference_path(reference_dir, speaker_id)
            if legacy.is_file():
                path = legacy
        resolved.append(path if path.is_file() else None)
    return resolved


def load_wav(path: PathLike, target_sr: int = 16000) -> np.ndarray:
    """Load a mono WAV as 16 kHz float32, resampling when needed."""
    import soundfile as sf  # type: ignore

    audio, sample_rate = sf.read(str(path), dtype="float32", always_2d=False)
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1).astype(np.float32)
    if arr.ndim != 1:
        raise ValueError(f"audio must be mono (got shape {arr.shape})")
    if arr.size == 0:
        raise ValueError("audio file is empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("audio contains non-finite samples")
    if int(sample_rate) != int(target_sr):
        from scipy.signal import resample_poly  # type: ignore

        g = math.gcd(int(sample_rate), int(target_sr))
        arr = resample_poly(
            arr, int(target_sr) // g, int(sample_rate) // g
        ).astype(np.float32)
    return np.ascontiguousarray(arr, dtype=np.float32)


def write_reference_wav(
    path: PathLike, audio: np.ndarray, sample_rate: int = 16000
) -> Path:
    """Atomically write a reference WAV with 0600 file / 0700 parent perms."""
    import soundfile as sf  # type: ignore

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(target.parent, 0o700)
    except OSError:
        pass
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("reference audio must be a non-empty mono 1-D array")
    if not np.all(np.isfinite(arr)):
        raise ValueError("reference audio contains non-finite samples")
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp.wav", dir=str(target.parent)
    )
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        sf.write(str(tmp), arr, int(sample_rate), subtype="FLOAT")
        os.chmod(tmp, 0o600)
        os.replace(tmp, target)
        os.chmod(target, 0o600)
    except Exception:
        try:
            if tmp.exists():
                tmp.unlink()
        finally:
            raise
    return target


__all__ = [
    "legacy_reference_path",
    "load_wav",
    "reference_path",
    "resolve_reference_paths",
    "safe_speaker_name",
    "speaker_reference_stem",
    "write_reference_wav",
]
