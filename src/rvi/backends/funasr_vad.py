"""Streaming FunASR FSMN-VAD adapter.

FunASR ``fsmn-vad`` is a streaming model called on fixed audio chunks
(200 ms by default). Its ``generate`` returns a list of timestamp events in
milliseconds; this adapter converts them into 10 ms ``VadFrame`` labels and
queues frames so that each ``process_frame`` returns at most one frame.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Deque, List, Optional, Tuple

import numpy as np

from ..models import require_model_dir
from ..types import VadFrame
from .base import BackendUnavailableError


class FsmnVadBackend:
    def __init__(
        self,
        model: Any = None,
        model_name: Optional[str] = None,
        device: str = "cpu",
        sample_rate: int = 16000,
        frame_ms: int = 10,
        chunk_ms: int = 200,
        rtf_avg_log_enabled: bool = False,
    ) -> None:
        if frame_ms <= 0 or chunk_ms <= 0 or chunk_ms % frame_ms != 0:
            raise ValueError("chunk_ms must be a positive multiple of frame_ms")
        self._model = model
        self._model_name = model_name
        self._device = device
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.chunk_ms = chunk_ms
        self.rtf_avg_log_enabled = bool(rtf_avg_log_enabled)
        self._chunk_frames = chunk_ms // frame_ms
        self._loaded = model is not None
        self.reset()

    # ---- lifecycle -------------------------------------------------------
    def reset(self) -> None:
        self._cache: Any = {}
        self._pending_audio: List[np.ndarray] = []
        self._pending_timing: List[Tuple[int, int]] = []
        self._frame_samples: Optional[int] = None
        self._labels = bytearray()
        self._processed_frames = 0
        self._speech_state = False
        self._active_start_frame: Optional[int] = None
        # queue entries are (global_frame_index, start_sample, end_sample)
        self._out: Deque[Tuple[int, int, int]] = deque()
        self._flushed = False

    def _ensure_model(self) -> None:
        if self._loaded and self._model is not None:
            return
        try:
            from funasr import AutoModel  # type: ignore
        except Exception as exc:  # pragma: no cover - depends on environment
            raise BackendUnavailableError(
                "FunASR is not installed; install with `pip install funasr torch "
                "torchaudio` and run `python3 scripts/download_models.py` to "
                "populate <project>/models/vad/fsmn-vad."
            ) from exc
        model_ref = self._model_name
        if model_ref is None:
            try:
                model_ref = str(require_model_dir("vad"))
            except FileNotFoundError as exc:
                raise BackendUnavailableError(str(exc)) from exc
            self._model_name = model_ref
        try:  # pragma: no cover - depends on model environment
            self._model = AutoModel(
                model=model_ref,
                device=self._device,
                disable_update=True,
                disable_pbar=not self.rtf_avg_log_enabled,
            )
            self._loaded = True
        except Exception as exc:  # pragma: no cover
            raise BackendUnavailableError(
                f"failed to load FunASR VAD model {model_ref!r}: {exc}"
            ) from exc

    # ---- event parsing ---------------------------------------------------
    def _ensure_labels(self, n_frames: int, carry: bool) -> None:
        if len(self._labels) < n_frames:
            fill = b"\x01" if carry else b"\x00"
            self._labels.extend(fill * (n_frames - len(self._labels)))

    def _mark(self, beg_frame: int, end_frame: int, value: bool) -> None:
        beg = max(0, min(int(beg_frame), len(self._labels)))
        end = max(beg, min(int(end_frame), len(self._labels)))
        if end > beg:
            self._labels[beg:end] = (b"\x01" if value else b"\x00") * (end - beg)

    def _ms_to_frame_start(self, ms: int) -> int:
        return max(0, int(ms) // self.frame_ms)

    def _ms_to_frame_end(self, ms: int) -> int:
        return max(0, (int(ms) + self.frame_ms - 1) // self.frame_ms)

    def _apply_events(self, values: Any, processed_end: int) -> None:
        if not values:
            return
        for event in values:
            if not isinstance(event, (list, tuple)) or len(event) != 2:
                continue
            try:
                beg = int(event[0])
                end = int(event[1])
            except (TypeError, ValueError):
                continue
            if beg == -1 and end == -1:
                continue
            if beg == -1:
                # Speech end: [-1, end_ms]
                f_end = min(self._ms_to_frame_end(end), processed_end)
                f_start = self._active_start_frame
                if f_start is None:
                    f_start = 0
                f_start = max(0, min(f_start, processed_end))
                self._mark(f_start, f_end, True)
                self._mark(f_end, processed_end, False)
                self._speech_state = False
                self._active_start_frame = None
            elif end == -1:
                # Speech start: [beg_ms, -1]
                f_start = min(self._ms_to_frame_start(beg), processed_end)
                self._mark(f_start, processed_end, True)
                self._active_start_frame = f_start
                self._speech_state = True
            else:
                # Complete segment: [beg_ms, end_ms]
                f_start = min(self._ms_to_frame_start(beg), processed_end)
                f_end = min(self._ms_to_frame_end(end), processed_end)
                if f_end > f_start:
                    self._mark(f_start, f_end, True)
                self._speech_state = False
                self._active_start_frame = None

    def _run_model(self, audio: np.ndarray, is_final: bool) -> Any:
        self._ensure_model()
        assert self._model is not None
        result = self._model.generate(
            input=audio,
            cache=self._cache,
            is_final=is_final,
            chunk_size=self.chunk_ms,
            # FunASR 1.4.x defaults dynamic_silence=True with a 2 s endpoint
            # schedule for short utterances, which stacks on top of the
            # engine's own end_silence_ms and inflates endpoint latency to
            # ~2.6 s.  Disable it and let the model config's fixed
            # max_end_silence_time (800 ms) plus engine endpointing decide.
            dynamic_silence=False,
        )
        first = result
        if isinstance(result, (list, tuple)):
            first = result[0] if result else {}
        if isinstance(first, dict):
            self._cache = first.get("cache", self._cache)
            return first.get("value", [])
        self._cache = getattr(first, "cache", self._cache)
        return getattr(first, "value", [])

    # ---- streaming interface --------------------------------------------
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
        if self._frame_samples is None:
            self._frame_samples = int(arr.size)
        elif arr.size != self._frame_samples:
            raise ValueError("all frames must have the same sample length")
        self._pending_audio.append(np.array(arr, dtype=np.float32, copy=True))
        self._pending_timing.append((int(start_sample), int(end_sample)))

        if len(self._pending_audio) >= self._chunk_frames:
            self._process_pending(is_final=False)
        return self._pop_queued()

    def _process_pending(self, is_final: bool) -> None:
        if not self._pending_audio:
            return
        n = len(self._pending_audio)
        start_frame = self._processed_frames
        self._ensure_labels(start_frame + n, carry=self._speech_state)
        audio = np.concatenate(self._pending_audio)
        timing = list(self._pending_timing)
        self._pending_audio.clear()
        self._pending_timing.clear()

        values = self._run_model(audio, is_final=is_final)
        processed_end = start_frame + n
        self._apply_events(values, processed_end)
        if is_final and self._speech_state:
            # Close any segment left open at end of stream.
            f_start = self._active_start_frame if self._active_start_frame is not None else start_frame
            self._mark(f_start, processed_end, True)
            self._speech_state = False
            self._active_start_frame = None
        for k in range(n):
            s, e = timing[k]
            self._out.append((start_frame + k, s, e))
        self._processed_frames = processed_end

    def _pop_queued(self) -> Optional[VadFrame]:
        if not self._out:
            return None
        idx, s, e = self._out.popleft()
        speech = bool(self._labels[idx]) if idx < len(self._labels) else False
        return VadFrame(
            start_sample=s,
            end_sample=e,
            is_speech=speech,
            probability=1.0 if speech else 0.0,
        )

    def flush(self) -> List[VadFrame]:
        if self._flushed:
            return []
        self._flushed = True
        if self._pending_audio:
            self._process_pending(is_final=True)
        elif self._processed_frames > 0 and self._loaded:
            # Give the model a final call to close trailing events.
            try:
                values = self._run_model(np.zeros(0, dtype=np.float32), is_final=True)
            except Exception:
                values = []
            self._apply_events(values, self._processed_frames)
            if self._speech_state:
                f_start = (
                    self._active_start_frame
                    if self._active_start_frame is not None
                    else max(0, self._processed_frames - 1)
                )
                self._mark(f_start, self._processed_frames, True)
                self._speech_state = False
                self._active_start_frame = None
        else:
            return []
        frames: List[VadFrame] = []
        while self._out:
            vf = self._pop_queued()
            if vf is not None:
                frames.append(vf)
        return frames


__all__ = ["FsmnVadBackend"]
