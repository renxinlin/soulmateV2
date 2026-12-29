"""TTS session state machine: synthesis -> playback -> actual played reference."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Tuple

import numpy as np

from .audio import resample_linear, slice_samples
from .config import TtsConfig
from .reference import EchoReferenceBuffer
from .types import (
    AudioChunk,
    AudioFormat,
    CancelToken,
    TtsAudio,
    TtsBackend,
    TtsBackendError,
    TtsCancelledError,
    TtsError,
    TtsEvent,
    TtsHandle,
    TtsRequest,
    TtsState,
    TtsUnavailableError,
)


@dataclass
class _PendingItem:
    request: TtsRequest
    handle: TtsHandle
    token: CancelToken
    started: bool = False
    playback_started: bool = False
    finished: bool = False

    @property
    def request_id(self) -> str:
        return self.handle.request_id


class TtsSession:
    """Owns synthesis/playback queue, cancellation and AEC reference buffer.

    The session never imports or calls ``VoiceInputEngine``; the host main
    loop polls :meth:`reference_for_chunk` and :attr:`is_tts_active` (or uses
    :class:`TtsAecBridge`) and passes them to ``process_chunk``.
    """

    def __init__(
        self,
        backend: TtsBackend,
        sink,
        *,
        config: Optional[TtsConfig] = None,
        reference_buffer: Optional[EchoReferenceBuffer] = None,
        on_event=None,
    ) -> None:
        if backend is None:
            raise ValueError("backend is required")
        if sink is None:
            raise ValueError("sink is required")
        cfg = config or TtsConfig()
        if not isinstance(cfg, TtsConfig):
            raise TypeError("config must be a TtsConfig")
        self.config = cfg
        self.backend = backend
        self.sink = sink
        self._on_event = on_event
        self._format = AudioFormat(
            sample_rate=cfg.sample_rate,
            channels=1,
            sample_dtype="float32",
        )
        buffer = reference_buffer or EchoReferenceBuffer(
            sample_rate=cfg.sample_rate,
            capacity_ms=cfg.reference_ring_ms,
            ref_delay_samples=cfg.ref_delay_samples,
        )
        if not isinstance(buffer, EchoReferenceBuffer):
            raise TypeError("reference_buffer must be an EchoReferenceBuffer")
        self._reference_buffer = buffer
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._sink_lock = threading.RLock()
        self._state = TtsState.IDLE
        self._closed = False
        self._queue: Deque[_PendingItem] = deque()
        self._current: Optional[_PendingItem] = None
        self._tts_active = False
        self._playback_epoch = 0
        self._events: List[TtsEvent] = []
        self._counter = 0
        self._sink_opened = False
        self._backend_loaded = False
        self._worker = threading.Thread(
            target=self._worker_loop,
            name="rvi-tts-session",
            daemon=True,
        )
        self._worker.start()

    # ------------------------------------------------------------------
    # Public state/inspection
    # ------------------------------------------------------------------
    @property
    def state(self) -> TtsState:
        with self._lock:
            return self._state

    @property
    def is_tts_active(self) -> bool:
        with self._lock:
            return bool(self._tts_active)

    @property
    def playback_epoch(self) -> int:
        with self._lock:
            return int(self._playback_epoch)

    @property
    def reference_buffer(self) -> EchoReferenceBuffer:
        return self._reference_buffer

    @property
    def events(self) -> Tuple[TtsEvent, ...]:
        with self._lock:
            return tuple(self._events)

    # ------------------------------------------------------------------
    # Request lifecycle
    # ------------------------------------------------------------------
    def speak(
        self, request: TtsRequest, *, interrupt_current: Optional[bool] = None
    ) -> TtsHandle:
        if not isinstance(request, TtsRequest):
            raise TypeError("request must be a TtsRequest")
        if interrupt_current is None:
            interrupt_current = bool(self.config.interrupt_on_new_speak)
        with self._lock:
            if self._closed:
                raise RuntimeError("TtsSession is closed")
        if interrupt_current:
            self.interrupt("interrupted_by_new_speak")
        with self._lock:
            if self._closed:
                raise RuntimeError("TtsSession is closed")
            self._counter += 1
            rid = request.request_id or f"tts-{self._counter}"
            if not request.request_id:
                request = TtsRequest(
                    text=request.text,
                    language=request.language,
                    voice_id=request.voice_id,
                    speed=request.speed,
                    volume=request.volume,
                    sample_rate=request.sample_rate,
                    stream=request.stream,
                    request_id=rid,
                    extra=dict(request.extra),
                )
            token = CancelToken()
            handle = TtsHandle(
                rid,
                token=token,
                cancel_callback=self._on_handle_cancel,
            )
            item = _PendingItem(request=request, handle=handle, token=token)
            self._queue.append(item)
            self._cond.notify_all()
            return handle

    def interrupt(self, reason: str = "barge_in") -> None:
        text = str(reason or "interrupted")
        events: List[Tuple[str, str, str]] = []
        with self._lock:
            if self._closed:
                return
            queued = list(self._queue)
            self._queue.clear()
            for item in queued:
                if not item.finished:
                    item.token.cancel()
                    item.finished = True
                    item.handle._complete(cancelled=True)
            current = self._current
            if current is not None and not current.finished:
                current.token.cancel()
                events = self._cancel_current_locked(current, text)
            elif self._tts_active:
                self._state = TtsState.STOPPING
                self._stop_sink_locked(self.config.fade_out_ms)
                self._tts_active = False
                self._playback_epoch += 1
                self._state = TtsState.IDLE
            self._cond.notify_all()
        self._emit_pending(events)

    def wait(self, timeout: Optional[float] = None) -> bool:
        deadline = None
        if timeout is not None:
            deadline = time.monotonic() + max(0.0, float(timeout))
        with self._cond:
            while True:
                busy = bool(self._queue) or (
                    self._current is not None and not self._current.finished
                )
                idle_state = self._state not in (
                    TtsState.LOADING,
                    TtsState.SYNTHESIZING,
                    TtsState.PLAYING,
                    TtsState.STOPPING,
                )
                if not busy and idle_state:
                    return True
                if self._closed and not busy:
                    return True
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        return False
                    self._cond.wait(remaining)
                else:
                    self._cond.wait(0.05)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            for item in list(self._queue):
                item.token.cancel()
                item.finished = True
                item.handle._complete(cancelled=True)
            self._queue.clear()
            current = self._current
            if current is not None and not current.finished:
                current.token.cancel()
                current.finished = True
                current.handle._complete(cancelled=True)
                self._current = None
            if self._tts_active or self._state in (
                TtsState.PLAYING,
                TtsState.STOPPING,
            ):
                self._state = TtsState.STOPPING
                self._stop_sink_locked(self.config.fade_out_ms)
            self._tts_active = False
            self._playback_epoch += 1
            self._state = TtsState.CLOSED
            self._cond.notify_all()
        worker = self._worker
        if (
            worker is not None
            and worker.is_alive()
            and worker is not threading.current_thread()
        ):
            worker.join(timeout=1.0)
        with self._sink_lock:
            close_sink = getattr(self.sink, "close", None)
            if callable(close_sink):
                try:
                    close_sink()
                except Exception:
                    pass
            self._sink_opened = False
        close_backend = getattr(self.backend, "close", None)
        if callable(close_backend):
            try:
                close_backend()
            except Exception:
                pass
        with self._lock:
            self._cond.notify_all()

    def reference_for_chunk(
        self, chunk_start_sample: int, n_samples: int
    ) -> Optional[np.ndarray]:
        return self._reference_buffer.read_aligned(
            chunk_start_sample, n_samples
        )

    # ------------------------------------------------------------------
    # Worker thread
    # ------------------------------------------------------------------
    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while not self._queue and not self._closed:
                    self._cond.wait()
                if not self._queue:
                    if self._closed:
                        return
                    continue
                item = self._queue.popleft()
                if item.finished or self._closed:
                    self._cond.notify_all()
                    continue
                self._current = item
                self._cond.notify_all()
            try:
                self._process_item(item)
            except Exception:
                # Defensive: never let the worker die.
                self._handle_worker_error(
                    item, TtsBackendError("unhandled TTS worker error")
                )
            finally:
                with self._cond:
                    if self._current is item and item.finished:
                        self._current = None
                    self._cond.notify_all()

    def _process_item(self, item: _PendingItem) -> None:
        token = item.token
        emit_started = False
        early: List[Tuple[str, str, str]] = []
        with self._lock:
            if item.finished:
                return
            if token.cancelled or self._closed:
                early = self._complete_cancelled_locked(item, "cancelled")
                done_early = True
            else:
                done_early = False
                self._state = (
                    TtsState.LOADING
                    if not self._backend_loaded
                    else TtsState.SYNTHESIZING
                )
                if not item.started:
                    item.started = True
                    emit_started = True
        if done_early:
            self._emit_pending(early)
            return
        if emit_started:
            self._emit_event("started", item.request_id, "")
        try:
            self._ensure_backend_loaded()
            token.raise_if_cancelled()
            with self._lock:
                if item.finished:
                    return
                if token.cancelled or self._closed:
                    early = self._complete_cancelled_locked(item, "cancelled")
                    done_early = True
                else:
                    self._state = TtsState.SYNTHESIZING
                    done_early = False
            if done_early:
                self._emit_pending(early)
                return
            self._synthesize_and_play(item)
            with self._lock:
                if not item.finished:
                    early = self._complete_cancelled_locked(item, "cancelled")
                else:
                    early = []
            self._emit_pending(early)
        except TtsCancelledError:
            self._handle_worker_cancel(item)
        except Exception as exc:
            self._handle_worker_error(item, exc)

    # ------------------------------------------------------------------
    # Synthesis / normalization
    # ------------------------------------------------------------------
    def _ensure_backend_loaded(self) -> None:
        if self._backend_loaded:
            return
        load_fn = getattr(self.backend, "load", None)
        if callable(load_fn):
            try:
                load_fn(self.config)
            except TtsCancelledError:
                raise
            except TtsUnavailableError:
                raise
            except Exception as exc:
                raise TtsUnavailableError(
                    f"failed to load TTS backend: {exc}"
                ) from exc
        self._backend_loaded = True

    def _normalize_chunk(
        self, raw: object, target_rate: int, seq: int
    ) -> AudioChunk:
        if not isinstance(raw, AudioChunk):
            raise TtsBackendError("TTS stream must yield AudioChunk objects")
        samples = raw.samples
        rate = int(raw.sample_rate)
        if rate != target_rate:
            data = resample_linear(samples, rate, target_rate)
        else:
            data = np.array(samples, dtype=np.float32, copy=True)
        if data.size == 0:
            raise TtsBackendError("TTS backend produced an empty chunk")
        return AudioChunk(
            samples=data,
            sample_rate=target_rate,
            seq=seq,
            is_final=raw.is_final,
            text_span=raw.text_span,
        )

    def _normalize_audio(self, audio: object, target_rate: int) -> np.ndarray:
        if isinstance(audio, (TtsAudio, AudioChunk)):
            samples = audio.samples
            rate = int(audio.sample_rate)
        elif hasattr(audio, "samples") and hasattr(audio, "sample_rate"):
            try:
                samples = np.asarray(audio.samples, dtype=np.float32)
                rate = int(audio.sample_rate)
            except Exception as exc:
                raise TtsBackendError("invalid TTS audio result") from exc
            if samples.ndim != 1 or samples.size == 0:
                raise TtsBackendError("TTS audio must be non-empty mono 1-D")
            if not np.all(np.isfinite(samples)):
                raise TtsBackendError("TTS audio contains non-finite samples")
        else:
            raise TtsBackendError(
                "TTS backend synthesize() must return TtsAudio"
            )
        if rate <= 0:
            raise TtsBackendError("invalid TTS sample_rate")
        if rate != target_rate:
            data = resample_linear(samples, rate, target_rate)
        else:
            data = np.array(samples, dtype=np.float32, copy=True)
        if data.size == 0:
            raise TtsBackendError("TTS backend produced empty audio")
        if not np.all(np.isfinite(data)):
            raise TtsBackendError("resampled TTS audio is invalid")
        return data

    def _iter_chunks(self, item: _PendingItem):
        cfg = self.config
        request = item.request
        token = item.token
        target = cfg.sample_rate
        backend = self.backend
        try:
            supports_streaming = bool(
                getattr(backend, "supports_streaming", False)
            )
            if bool(request.stream) and supports_streaming:
                stream_fn = getattr(backend, "stream", None)
                if not callable(stream_fn):
                    raise TtsBackendError(
                        "TTS backend declares streaming but lacks stream()"
                    )
                iterator = stream_fn(request, cancel=token)
                seq = 0
                for raw in iterator:
                    token.raise_if_cancelled()
                    yield self._normalize_chunk(raw, target, seq)
                    seq += 1
            else:
                synth_fn = getattr(backend, "synthesize", None)
                if not callable(synth_fn):
                    raise TtsBackendError(
                        "TTS backend lacks synthesize()"
                    )
                audio = synth_fn(request, cancel=token)
                token.raise_if_cancelled()
                samples = self._normalize_audio(audio, target)
                for chunk in slice_samples(
                    samples,
                    chunk_samples=cfg.chunk_samples,
                    sample_rate=target,
                    text_length=len(request.text),
                ):
                    token.raise_if_cancelled()
                    yield chunk
        except TtsError:
            raise
        except Exception as exc:
            if token.cancelled:
                raise TtsCancelledError("cancelled") from exc
            raise TtsBackendError(f"TTS synthesis failed: {exc}") from exc

    # ------------------------------------------------------------------
    # Playback
    # ------------------------------------------------------------------
    def _synthesize_and_play(self, item: _PendingItem) -> None:
        token = item.token
        chunks = self._iter_chunks(item)
        try:
            chunk = next(chunks)
        except StopIteration as exc:
            raise TtsBackendError("TTS backend produced no audio") from exc
        token.raise_if_cancelled()
        self._begin_playback(item)
        self._emit_event("playback_started", item.request_id, "")
        written_samples = 0
        sample_rate = self.config.sample_rate
        while True:
            if item.finished or token.cancelled or self._closed:
                return
            with self._sink_lock:
                if item.finished or token.cancelled or self._closed:
                    return
                try:
                    self.sink.write(chunk)
                except TtsError:
                    raise
                except Exception as exc:
                    raise TtsBackendError(
                        f"playback write failed: {exc}"
                    ) from exc
            written_samples += int(chunk.samples.size)
            try:
                chunk = next(chunks)
            except StopIteration:
                break
            if item.finished or token.cancelled or self._closed:
                return

        budget = (
            written_samples / float(max(1, sample_rate))
            + max(0.5, self.config.playback_queue_ms / 1000.0)
            + 1.0
        )
        deadline = time.monotonic() + budget
        while True:
            done, events = self._cancelled_or_closed(item)
            if done:
                self._emit_pending(events)
                return
            with self._sink_lock:
                playing = self._sink_is_playing_locked()
            if not playing:
                break
            if time.monotonic() >= deadline:
                break
            time.sleep(0.002)
        self._finish_playback(item)

    def _begin_playback(self, item: _PendingItem) -> None:
        with self._lock:
            if (
                item.finished
                or item.token.cancelled
                or self._closed
                or self._current is not item
            ):
                raise TtsCancelledError("TTS request cancelled before playback")
            self._state = TtsState.PLAYING
            self._playback_epoch += 1
            epoch = self._playback_epoch
            self._tts_active = True
            try:
                with self._sink_lock:
                    if not self._sink_opened:
                        open_fn = getattr(self.sink, "open", None)
                        if callable(open_fn):
                            open_fn(self._format)
                        self._sink_opened = True
                    self._install_played_callback_locked(epoch)
                    start_fn = getattr(self.sink, "start", None)
                    if not callable(start_fn):
                        raise TtsBackendError(
                            "playback sink lacks start()"
                        )
                    start_fn()
                    item.playback_started = True
            except Exception as exc:
                self._tts_active = False
                self._playback_epoch += 1
                if isinstance(exc, TtsError):
                    raise
                raise TtsBackendError(
                    f"failed to start playback sink: {exc}"
                ) from exc

    def _install_played_callback_locked(self, epoch: int) -> None:
        set_cb = getattr(self.sink, "set_played_callback", None)
        if not callable(set_cb):
            return

        def _callback(start_sample: int, samples: np.ndarray) -> None:
            self._on_played_for_epoch(epoch, start_sample, samples)

        try:
            set_cb(_callback)
        except Exception as exc:
            raise TtsBackendError(
                f"failed to install played callback: {exc}"
            ) from exc

    def _on_played_for_epoch(
        self, epoch: int, start_sample: int, samples: np.ndarray
    ) -> None:
        with self._lock:
            if self._closed:
                return
            if int(epoch) != self._playback_epoch:
                return
            try:
                self._reference_buffer.on_played(start_sample, samples)
            except Exception:
                return

    def _finish_playback(self, item: _PendingItem) -> None:
        events: List[Tuple[str, str, str]] = []
        with self._lock:
            if item.finished or self._current is not item:
                return
            if item.token.cancelled or self._closed:
                events = self._complete_cancelled_locked(item, "cancelled")
            else:
                with self._sink_lock:
                    stop_fn = getattr(self.sink, "stop", None)
                    if callable(stop_fn):
                        try:
                            stop_fn(fade_out_ms=0)
                        except Exception:
                            pass
                self._tts_active = False
                self._playback_epoch += 1
                self._state = TtsState.IDLE
                self._current = None
                item.finished = True
                item.handle._complete()
                self._cond.notify_all()
                events = [("finished", item.request_id, "")]
        self._emit_pending(events)

    # ------------------------------------------------------------------
    # Cancellation / errors / sink helpers
    # ------------------------------------------------------------------
    def _cancel_current_locked(
        self, item: _PendingItem, reason: str
    ) -> List[Tuple[str, str, str]]:
        if item.finished:
            return []
        events: List[Tuple[str, str, str]] = []
        if item.playback_started or self._tts_active:
            self._state = TtsState.STOPPING
            self._stop_sink_locked(self.config.fade_out_ms)
            self._tts_active = False
            self._playback_epoch += 1
        if self._current is item:
            self._current = None
        item.finished = True
        item.handle._complete(cancelled=True)
        if self._state not in (TtsState.CLOSED,):
            self._state = TtsState.IDLE
        self._cond.notify_all()
        if item.started:
            events.append(("interrupted", item.request_id, reason))
        return events

    def _complete_cancelled_locked(
        self, item: _PendingItem, reason: str
    ) -> List[Tuple[str, str, str]]:
        return self._cancel_current_locked(item, reason)

    def _cancelled_or_closed(
        self, item: _PendingItem
    ) -> Tuple[bool, List[Tuple[str, str, str]]]:
        with self._lock:
            if item.finished:
                return True, []
            if item.token.cancelled or self._closed:
                return True, self._complete_cancelled_locked(
                    item, "cancelled"
                )
        return False, []

    def _handle_worker_cancel(self, item: _PendingItem) -> None:
        events: List[Tuple[str, str, str]] = []
        with self._lock:
            if not item.finished:
                events = self._complete_cancelled_locked(
                    item, "cancelled"
                )
            elif self._current is item:
                self._current = None
            self._cond.notify_all()
        self._emit_pending(events)

    def _handle_worker_error(
        self, item: _PendingItem, exc: BaseException
    ) -> None:
        events: List[Tuple[str, str, str]] = []
        with self._lock:
            if item.finished or self._closed:
                if self._current is item:
                    self._current = None
                self._cond.notify_all()
                return
            if isinstance(exc, TtsError):
                wrapped: BaseException = exc
            else:
                wrapped = TtsBackendError(
                    str(exc) or exc.__class__.__name__
                )
            if item.playback_started or self._tts_active:
                self._state = TtsState.STOPPING
                self._stop_sink_locked(self.config.fade_out_ms)
                self._tts_active = False
                self._playback_epoch += 1
            if self._current is item:
                self._current = None
            item.finished = True
            item.handle._complete(error=wrapped)
            self._state = TtsState.ERROR
            self._cond.notify_all()
            events = [("error", item.request_id, str(wrapped))]
        self._emit_pending(events)

    def _stop_sink_locked(self, fade_out_ms: int) -> None:
        with self._sink_lock:
            stop_fn = getattr(self.sink, "stop", None)
            if callable(stop_fn):
                try:
                    stop_fn(fade_out_ms=int(fade_out_ms))
                except Exception:
                    pass
            deadline = time.monotonic() + 0.25
            while self._sink_is_playing_locked():
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.001)

    def _sink_is_playing_locked(self) -> bool:
        try:
            value = self.sink.is_playing
            if callable(value):
                value = value()
            return bool(value)
        except Exception:
            return False

    def _on_handle_cancel(self, handle: TtsHandle) -> None:
        events: List[Tuple[str, str, str]] = []
        with self._lock:
            if self._closed:
                return
            for item in list(self._queue):
                if item.handle is handle:
                    self._queue.remove(item)
                    handle._token.cancel()
                    item.token.cancel()
                    item.finished = True
                    item.handle._complete(cancelled=True)
                    self._cond.notify_all()
                    return
            current = self._current
            if (
                current is not None
                and current.handle is handle
                and not current.finished
            ):
                current.token.cancel()
                events = self._cancel_current_locked(
                    current, "cancelled"
                )
                self._cond.notify_all()
        self._emit_pending(events)

    # ------------------------------------------------------------------
    # Events
    # ------------------------------------------------------------------
    def _emit_event(self, kind: str, request_id: str, detail: str = "") -> None:
        with self._lock:
            event = TtsEvent(
                kind=kind,
                request_id=str(request_id),
                at_sample=0,
                detail=str(detail),
            )
            self._events.append(event)
        self._dispatch_event(event)

    def _emit_pending(
        self, events: List[Tuple[str, str, str]]
    ) -> None:
        for kind, request_id, detail in events:
            self._emit_event(kind, request_id, detail)

    def _dispatch_event(self, event: TtsEvent) -> None:
        callback = self._on_event
        if callback is None:
            return
        try:
            callback(event)
        except Exception:
            pass


__all__ = ["TtsSession"]
