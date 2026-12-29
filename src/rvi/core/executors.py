"""Async executors for overlap separation scheduling and per-branch ASR."""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

from ..types import AsrResult


class _TimeoutSentinel:
    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return "<TIMEOUT>"


TIMEOUT = _TimeoutSentinel()


def call_with_timeout(
    fn: Callable[[], Any],
    timeout: Optional[float],
    *,
    on_late: Optional[Callable[[], None]] = None,
) -> Any:
    """Run ``fn`` in a daemon thread and return TIMEOUT if it exceeds ``timeout``.

    Python cannot kill a running thread; a late completion is discarded and
    ``on_late`` is invoked exactly once.
    """

    if timeout is not None and timeout <= 0:
        return TIMEOUT
    box: dict = {}
    done = threading.Event()
    late_flag = {"timed_out": False, "late_counted": False}
    lock = threading.Lock()

    def runner() -> None:
        try:
            box["value"] = fn()
        except Exception as exc:  # pragma: no branch - propagated below
            box["error"] = exc
        finally:
            done.set()
            with lock:
                should_count = late_flag["timed_out"] and not late_flag["late_counted"]
                if should_count:
                    late_flag["late_counted"] = True
            if should_count and on_late is not None:
                on_late()

    thread = threading.Thread(target=runner, name="rvi-branch-call", daemon=True)
    thread.start()
    if timeout is None:
        done.wait()
    else:
        done.wait(max(0.0, float(timeout)))
    with lock:
        if done.is_set():
            if "error" in box:
                raise box["error"]
            return box.get("value")
        late_flag["timed_out"] = True
    return TIMEOUT


@dataclass
class AsrTask:
    kind: str
    audio: np.ndarray
    start_sample: int
    end_sample: int
    sample_rate: int
    submitted_at: float = field(default_factory=time.monotonic)
    started_at: Optional[float] = None
    done: threading.Event = field(default_factory=threading.Event)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    result: Optional[AsrResult] = None
    error: Optional[BaseException] = None
    timed_out: bool = False
    cancelled: bool = False
    _late_counted: bool = False

    def complete(self, result: Optional[AsrResult], error: Optional[BaseException]) -> bool:
        """Store outcome; return True if this was a late (timed-out) result."""

        with self._lock:
            self.result = result
            self.error = error
            self.done.set()
            if self.timed_out and not self._late_counted:
                self._late_counted = True
                return True
            return False


@dataclass(frozen=True)
class AsrTaskOutcome:
    status: str  # ok | error | timeout | cancelled
    result: Optional[AsrResult] = None
    error: Optional[str] = None


class AsrExecutor:
    """Bounded-concurrency daemon ASR executor with per-task timeouts."""

    def __init__(
        self,
        backend: Any,
        *,
        sample_rate: int = 16000,
        max_concurrency: int = 1,
        metrics: Any = None,
    ) -> None:
        if backend is None:
            raise ValueError("backend is required")
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be positive")
        self.backend = backend
        self.sample_rate = int(sample_rate)
        self.max_concurrency = int(max_concurrency)
        self.metrics = metrics
        self._queue: "queue.Queue[Optional[AsrTask]]" = queue.Queue()
        self._closed = False
        self._lock = threading.Lock()
        self._threads = [
            threading.Thread(
                target=self._worker_loop,
                name=f"rvi-asr-{i}",
                daemon=True,
            )
            for i in range(self.max_concurrency)
        ]
        for thread in self._threads:
            thread.start()

    def submit(
        self,
        audio: np.ndarray,
        start_sample: int,
        end_sample: int,
        *,
        kind: str = "tse",
    ) -> AsrTask:
        arr = np.array(np.asarray(audio, dtype=np.float32), copy=True)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError("ASR audio must be a non-empty mono 1-D array")
        if not np.all(np.isfinite(arr)):
            raise ValueError("ASR audio contains non-finite samples")
        task = AsrTask(
            kind=str(kind),
            audio=arr,
            start_sample=int(start_sample),
            end_sample=int(end_sample),
            sample_rate=self.sample_rate,
        )
        with self._lock:
            if self._closed:
                raise RuntimeError("AsrExecutor is closed")
            self._queue.put(task)
        if self.metrics is not None:
            self.metrics.inc("asr_requests")
        return task

    def wait(self, task: AsrTask, timeout: Optional[float] = None) -> AsrTaskOutcome:
        if timeout is None:
            task.done.wait()
        else:
            task.done.wait(max(0.0, float(timeout)))
        with task._lock:
            if task.cancelled:
                return AsrTaskOutcome(status="cancelled")
            if task.done.is_set():
                if task.error is not None:
                    msg = str(task.error) or task.error.__class__.__name__
                    return AsrTaskOutcome(status="error", error=msg)
                return AsrTaskOutcome(status="ok", result=task.result)
            if not task.timed_out:
                task.timed_out = True
        return AsrTaskOutcome(status="timeout")

    def cancel(self, task: AsrTask) -> None:
        with task._lock:
            if not task.done.is_set():
                task.cancelled = True

    def _worker_loop(self) -> None:
        while True:
            task = self._queue.get()
            if task is None:
                self._queue.task_done()
                return
            try:
                if task.cancelled:
                    task.complete(None, None)
                    continue
                task.started_at = time.monotonic()
                if self.metrics is not None:
                    waited_ms = max(0.0, (task.started_at - task.submitted_at) * 1000.0)
                    if waited_ms > 0.0:
                        self.metrics.add("asr_concurrency_blocked_ms", waited_ms)
                try:
                    result = self.backend.transcribe(
                        task.audio.copy(),
                        task.start_sample,
                        task.end_sample,
                        task.sample_rate,
                    )
                    if not isinstance(result, AsrResult):
                        text = getattr(result, "text", "")
                        result = AsrResult(
                            text=str(text or ""),
                            language=str(getattr(result, "language", "") or ""),
                            emotion=str(getattr(result, "emotion", "") or ""),
                            events=tuple(getattr(result, "events", ()) or ()),
                        )
                    late = task.complete(result, None)
                except Exception as exc:
                    late = task.complete(None, exc)
                    if self.metrics is not None:
                        self.metrics.inc("asr_errors")
                if late and self.metrics is not None:
                    self.metrics.inc("late_branch_results_dropped")
            finally:
                self._queue.task_done()

    def close(self, *, cancel_pending: bool = True) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        if cancel_pending:
            while True:
                try:
                    pending = self._queue.get_nowait()
                except queue.Empty:
                    break
                if pending is not None:
                    self.cancel(pending)
                    pending.complete(None, None)
                self._queue.task_done()
        for _ in self._threads:
            self._queue.put(None)
        for thread in self._threads:
            thread.join(timeout=0.2)


class SeparationScheduler:
    """Single-worker bounded-overflow scheduler for overlap separation jobs."""

    def __init__(
        self,
        worker_fn: Callable[[Any], None],
        *,
        max_queue_size: int = 8,
        on_drop: Optional[Callable[[Any], None]] = None,
    ) -> None:
        if max_queue_size < 1:
            raise ValueError("max_queue_size must be positive")
        self._worker_fn = worker_fn
        self._on_drop = on_drop
        self._queue: "queue.Queue[Optional[Any]]" = queue.Queue(
            maxsize=max_queue_size
        )
        self._closed = False
        self._lock = threading.Lock()
        self._worker = threading.Thread(
            target=self._worker_loop, name="rvi-separation-worker", daemon=True
        )
        self._worker.start()

    def submit(self, task: Any) -> bool:
        rejected = False
        with self._lock:
            if self._closed:
                rejected = True
            else:
                try:
                    self._queue.put_nowait(task)
                    return True
                except queue.Full:
                    rejected = True
        if rejected and self._on_drop is not None:
            try:
                self._on_drop(task)
            except Exception:
                pass
        return False

    def _worker_loop(self) -> None:
        while True:
            task = self._queue.get()
            if task is None:
                self._queue.task_done()
                return
            try:
                self._worker_fn(task)
            except Exception:
                # Worker callbacks are responsible for result delivery; never
                # let one failed job kill the scheduler thread.
                pass
            finally:
                self._queue.task_done()

    def close(self, *, wait: bool = True, timeout: float = 5.0) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        if not wait:
            while True:
                try:
                    pending = self._queue.get_nowait()
                except queue.Empty:
                    break
                if pending is not None and self._on_drop is not None:
                    try:
                        self._on_drop(pending)
                    except Exception:
                        pass
                self._queue.task_done()
        try:
            self._queue.put(None, timeout=max(0.0, timeout) if wait else 0.1)
        except queue.Full:
            pass
        self._worker.join(timeout=timeout if wait else 0.1)


__all__ = [
    "AsrExecutor",
    "AsrTask",
    "AsrTaskOutcome",
    "SeparationScheduler",
    "TIMEOUT",
    "call_with_timeout",
]
