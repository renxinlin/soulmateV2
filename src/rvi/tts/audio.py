"""Deterministic signal helpers for the optional TTS package."""

from __future__ import annotations

from typing import Optional

import numpy as np


def resample_linear(
    samples: np.ndarray, src_rate: int, dst_rate: int
) -> np.ndarray:
    """Linear resampling for mono float32 audio (deterministic, dependency-free)."""

    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError("samples must be mono 1-D")
    src = int(src_rate)
    dst = int(dst_rate)
    if src <= 0 or dst <= 0:
        raise ValueError("sample rates must be positive")
    if arr.size == 0:
        return arr.copy()
    if src == dst:
        return np.array(arr, dtype=np.float32, copy=True)
    out_n = int(round(arr.size * float(dst) / float(src)))
    if out_n <= 0:
        return np.zeros(0, dtype=np.float32)
    if arr.size == 1:
        return np.full(out_n, float(arr[0]), dtype=np.float32)
    # Map output sample k to input coordinate k * src / dst.
    positions = np.arange(out_n, dtype=np.float64) * (float(src) / float(dst))
    positions = np.clip(positions, 0.0, float(arr.size - 1))
    src_idx = np.arange(arr.size, dtype=np.float64)
    out = np.interp(positions, src_idx, arr.astype(np.float64))
    return out.astype(np.float32)


def slice_samples(
    samples: np.ndarray,
    *,
    chunk_samples: int,
    sample_rate: int,
    text_length: int = 0,
) -> list:
    """Split mono PCM into :class:`AudioChunk` objects of ``chunk_samples``."""

    from .types import AudioChunk

    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("samples must be non-empty mono 1-D audio")
    n = max(1, int(chunk_samples))
    chunks = []
    total = arr.size
    start = 0
    seq = 0
    while start < total:
        end = min(total, start + n)
        is_final = end >= total
        span = (0, int(text_length)) if is_final and text_length > 0 else (0, 0)
        chunks.append(
            AudioChunk(
                samples=arr[start:end],
                sample_rate=int(sample_rate),
                seq=seq,
                is_final=is_final,
                text_span=span,
            )
        )
        start = end
        seq += 1
    return chunks


__all__ = ["resample_linear", "slice_samples"]
