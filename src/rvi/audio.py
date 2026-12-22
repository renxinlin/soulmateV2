"""Audio buffering helpers."""

from __future__ import annotations

from collections import deque
from typing import Deque, List, Optional, Tuple

import numpy as np


class AudioRingBuffer:
    """Bounded, contiguous, sample-indexed ring buffer for mono float32 audio.

    Samples are stored in fixed-size chunks. Appends must be contiguous with
    the previously appended audio. When the capacity is exceeded, the oldest
    samples are evicted from the head.
    """

    def __init__(self, max_samples: int) -> None:
        if max_samples <= 0:
            raise ValueError("max_samples must be positive")
        self._capacity = int(max_samples)
        self._chunks: Deque[Tuple[int, np.ndarray]] = deque()
        self._total = 0
        self._next_start: Optional[int] = None
        self._earliest = 0
        self._latest = 0

    def reset(self) -> None:
        self._chunks.clear()
        self._total = 0
        self._next_start = None
        self._earliest = 0
        self._latest = 0

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def total_samples(self) -> int:
        return self._total

    @property
    def earliest_sample(self) -> int:
        return self._earliest

    @property
    def latest_sample(self) -> int:
        """Exclusive end sample index of the newest buffered audio."""
        return self._latest

    def append(self, samples: np.ndarray, start_sample: Optional[int] = None) -> None:
        arr = np.asarray(samples, dtype=np.float32)
        if arr.ndim != 1:
            raise ValueError("AudioRingBuffer accepts mono 1-D audio only")
        if arr.size == 0:
            return
        if self._next_start is None:
            base = 0 if start_sample is None else int(start_sample)
            if start_sample is not None and base < 0:
                raise ValueError("start_sample must be non-negative")
        else:
            base = self._latest if start_sample is None else int(start_sample)
            if base != self._next_start:
                raise ValueError(
                    f"append must be contiguous: expected start {self._next_start}, got {base}"
                )
        # Copy so callers cannot mutate buffered audio after appending.
        arr = np.array(arr, dtype=np.float32, copy=True)
        if self._next_start is None:
            self._earliest = base
            self._next_start = base
        self._chunks.append((base, arr))
        self._total += arr.size
        self._latest = base + arr.size
        self._next_start = self._latest
        self._trim()

    def _trim(self) -> None:
        while self._total > self._capacity:
            excess = self._total - self._capacity
            first_start, first_arr = self._chunks[0]
            if excess >= first_arr.size:
                self._chunks.popleft()
                self._total -= first_arr.size
                self._earliest = first_start + first_arr.size
            else:
                self._chunks[0] = (first_start + excess, first_arr[excess:].copy())
                self._total -= excess
                self._earliest = first_start + excess
        if self._chunks:
            self._earliest = self._chunks[0][0]
        else:
            self._earliest = self._latest

    def get(self, start_sample: int, end_sample: int) -> np.ndarray:
        """Return audio for ``[start_sample, end_sample)`` as float32 mono."""
        start = int(start_sample)
        end = int(end_sample)
        if end <= start:
            raise ValueError("end_sample must be greater than start_sample")
        if self._next_start is None or start < self._earliest or end > self._latest:
            raise IndexError(
                f"requested range [{start}, {end}) outside buffered range "
                f"[{self._earliest}, {self._latest})"
            )
        parts: List[np.ndarray] = []
        for chunk_start, arr in self._chunks:
            chunk_end = chunk_start + arr.size
            if chunk_end <= start or chunk_start >= end:
                continue
            lo = max(start, chunk_start) - chunk_start
            hi = min(end, chunk_end) - chunk_start
            parts.append(arr[lo:hi])
        if not parts:
            raise IndexError(f"no samples available for [{start}, {end})")
        out = np.concatenate(parts).astype(np.float32, copy=False)
        if out.size != end - start:
            raise IndexError(
                f"incomplete audio range [{start}, {end}); got {out.size} samples"
            )
        return out

    def latest(self, n_samples: int) -> np.ndarray:
        """Return the newest ``n_samples`` (clamped to available audio)."""
        if n_samples <= 0:
            raise ValueError("n_samples must be positive")
        if self._next_start is None:
            raise IndexError("buffer is empty")
        start = max(self._earliest, self._latest - n_samples)
        return self.get(start, self._latest)


def rms(audio: np.ndarray) -> float:
    """Root-mean-square amplitude, safe for empty input."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(arr * arr)))


__all__ = ["AudioRingBuffer", "rms"]
