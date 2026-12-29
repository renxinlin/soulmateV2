"""Bounded ring buffer for actually played PCM aligned to a global sample clock."""

from __future__ import annotations

import threading
from typing import List, Optional, Tuple

import numpy as np


class EchoReferenceBuffer:
    """Stores bounded, sample-indexed ``played`` audio for AEC reference reads.

    ``on_played`` is called by the playback device with the PCM that actually
    left the output queue. ``read_aligned`` reads the exact aligned reference
    for a microphone chunk; if any part of the requested interval is not
    available (not yet played, evicted, or before delay compensation), it
    returns ``None`` instead of fabricating zeros.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        capacity_ms: float = 1000.0,
        ref_delay_samples: int = 0,
    ) -> None:
        if int(sample_rate) != sample_rate or sample_rate <= 0:
            raise ValueError("sample_rate must be a positive integer")
        if capacity_ms <= 0 or capacity_ms != capacity_ms:
            raise ValueError("capacity_ms must be a positive finite number")
        if int(ref_delay_samples) != ref_delay_samples or ref_delay_samples < 0:
            raise ValueError("ref_delay_samples must be a non-negative integer")
        self._sample_rate = int(sample_rate)
        self._capacity = max(1, int(round(sample_rate * capacity_ms / 1000.0)))
        self._ref_delay_samples = int(ref_delay_samples)
        self._lock = threading.RLock()
        self._segments: List[Tuple[int, np.ndarray]] = []
        self._earliest: Optional[int] = None
        self._latest: Optional[int] = None

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def capacity_ms(self) -> float:
        return self._capacity * 1000.0 / float(self._sample_rate)

    @property
    def capacity_samples(self) -> int:
        return self._capacity

    @property
    def ref_delay_samples(self) -> int:
        return self._ref_delay_samples

    @property
    def earliest_sample(self) -> Optional[int]:
        with self._lock:
            return self._earliest

    @property
    def latest_sample(self) -> Optional[int]:
        with self._lock:
            return self._latest

    @property
    def total_samples(self) -> int:
        with self._lock:
            return sum(arr.size for _, arr in self._segments)

    def reset(self) -> None:
        with self._lock:
            self._segments.clear()
            self._earliest = None
            self._latest = None

    def on_played(self, start_sample: int, samples: np.ndarray) -> None:
        if int(start_sample) != start_sample or start_sample < 0:
            raise ValueError("start_sample must be a non-negative integer")
        start = int(start_sample)
        try:
            arr = np.asarray(samples, dtype=np.float32)
        except Exception as exc:
            raise ValueError("samples must be a 1-D float32 array") from exc
        if arr.ndim != 1:
            raise ValueError("samples must be mono 1-D")
        if arr.size == 0:
            return
        if not np.all(np.isfinite(arr)):
            raise ValueError("samples contain non-finite values")
        data = np.array(arr, dtype=np.float32, copy=True)
        end = start + data.size
        with self._lock:
            remaining: List[Tuple[int, np.ndarray]] = []
            for seg_start, seg in self._segments:
                seg_end = seg_start + seg.size
                if seg_end <= start or seg_start >= end:
                    remaining.append((seg_start, seg))
                    continue
                if seg_start < start:
                    remaining.append(
                        (seg_start, np.array(seg[: start - seg_start], copy=True))
                    )
                if seg_end > end:
                    remaining.append(
                        (end, np.array(seg[end - seg_start :], copy=True))
                    )
            remaining.append((start, data))
            remaining.sort(key=lambda item: item[0])
            merged: List[Tuple[int, np.ndarray]] = []
            for seg_start, seg in remaining:
                if not seg.size:
                    continue
                if merged and merged[-1][0] + merged[-1][1].size == seg_start:
                    prev_start, prev = merged[-1]
                    merged[-1] = (
                        prev_start,
                        np.concatenate([prev, seg]).astype(np.float32, copy=False),
                    )
                else:
                    merged.append((seg_start, seg))
            latest_end = max(seg_start + seg.size for seg_start, seg in merged)
            cutoff = latest_end - self._capacity
            pruned: List[Tuple[int, np.ndarray]] = []
            for seg_start, seg in merged:
                seg_end = seg_start + seg.size
                if seg_end <= cutoff:
                    continue
                if seg_start < cutoff:
                    seg = np.array(seg[cutoff - seg_start :], copy=True)
                    seg_start = cutoff
                pruned.append((seg_start, seg))
            self._segments = pruned
            self._latest = latest_end
            self._earliest = pruned[0][0] if pruned else latest_end

    def read_aligned(
        self, chunk_start_sample: int, n_samples: int
    ) -> Optional[np.ndarray]:
        if int(chunk_start_sample) != chunk_start_sample:
            raise ValueError("chunk_start_sample must be an integer")
        if int(n_samples) != n_samples or n_samples <= 0:
            raise ValueError("n_samples must be a positive integer")
        start = int(chunk_start_sample) - self._ref_delay_samples
        end = start + int(n_samples)
        if start < 0:
            return None
        with self._lock:
            if not self._segments:
                return None
            if self._earliest is None or self._latest is None:
                return None
            if start < self._earliest or end > self._latest:
                return None
            parts: List[np.ndarray] = []
            cursor = start
            for seg_start, seg in self._segments:
                seg_end = seg_start + seg.size
                if seg_end <= cursor:
                    continue
                if seg_start > cursor:
                    return None
                lo = cursor - seg_start
                take = min(seg.size - lo, end - cursor)
                if take <= 0:
                    continue
                parts.append(seg[lo : lo + take])
                cursor += take
                if cursor >= end:
                    break
            if cursor != end:
                return None
            out = np.concatenate(parts).astype(np.float32, copy=False)
            if out.size != end - start:
                return None
            return np.array(out, dtype=np.float32, copy=True)


__all__ = ["EchoReferenceBuffer"]
