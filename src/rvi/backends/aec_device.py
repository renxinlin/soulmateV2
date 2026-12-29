"""Device-side AEC backends for RK3566/RK3588 boards (K11C et al).

Implements the deployment design in ``docs/18-k11c-rk3566-aec-deployment-design.md``:

* ``SpeexAecBackend``      — ctypes wrapper around libspeexdsp (RK3566 default).
* ``WebrtcAecBackend``     — ctypes wrapper around libwebrtc-audio-processing
  (WebRtcAec legacy C API; RK3588 default).
* ``RknnAecBackend``       — NPU neural AEC via rknnlite (stateful model).
* ``PassThroughAecBackend``— for mic-array modules with hardware AEC; keeps the
  engine's ``echo_active`` contract via a correlation estimator.
* ``AlignmentAecBackend``  — wrapper adding fixed ref->mic alignment to any
  inner backend, plus ``estimate_alignment_offset`` for calibration.

``create_aec_backend`` wires the fallback chain per SoC; the engine contract
(``AecBackend.process``) is unchanged in every case.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import threading
from dataclasses import dataclass, field
from typing import Deque, List, Optional, Tuple

import numpy as np

from .aec import LoopbackAec
from .base import BackendUnavailableError

__all__ = [
    "AecDeviceConfig",
    "AlignmentAecBackend",
    "PassThroughAecBackend",
    "RefDelayLine",
    "RknnAecBackend",
    "SpeexAecBackend",
    "WebrtcAecBackend",
    "create_aec_backend",
    "detect_soc",
    "estimate_alignment_offset",
]

_SILENCE_RMS = 1e-6

_BACKEND_NAMES = ("speex", "aec3", "rknn", "passthrough", "loopback")


@dataclass
class AecDeviceConfig:
    """Configuration shared by all device AEC backends."""

    backend: Optional[str] = None  # explicit override; SoC default when None
    sample_rate: int = 16000
    frame_ms: int = 10
    echo_tail_ms: int = 100  # adaptive filter tail (speex filter_length)
    corr_threshold: float = 0.6  # shared echo_active gate
    alignment_offset_samples: int = 0  # samples to delay ref; from calibration
    playback_delay_ms: int = 0  # webrtc AEC delay hint
    rknn_model: Optional[str] = None
    rknn_state_shape: Tuple[int, ...] = ()
    rknn_core_mask: str = "auto"  # auto | npu0 | npu1 | npu2 | npu3
    soc: Optional[str] = None  # explicit SoC override for detection


# ---------------------------------------------------------------------------
# Alignment / echo-activity helpers (pure numpy, fully testable)
# ---------------------------------------------------------------------------
def estimate_alignment_offset(
    mic: np.ndarray,
    ref: np.ndarray,
    sample_rate: int,
    max_delay_ms: int = 200,
) -> Tuple[int, float]:
    """Estimate the fixed delay of the echo path: ``mic ≈ delay(ref, offset)``.

    Returns ``(offset_samples, quality)`` where quality is the normalized
    correlation peak in [0, 1]. Runs on a recorded pulse pair during
    calibration (see ``scripts/calibrate_aec_alignment.py``).
    """
    mic_arr = np.asarray(mic, dtype=np.float64)
    ref_arr = np.asarray(ref, dtype=np.float64)
    if mic_arr.ndim != 1 or ref_arr.ndim != 1:
        raise ValueError("mic and ref must be mono 1-D arrays")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    n = min(mic_arr.size, ref_arr.size)
    if n == 0:
        return 0, 0.0
    mic_arr = mic_arr[:n]
    ref_arr = ref_arr[:n]
    max_lag = max(1, int(max_delay_ms * sample_rate // 1000))
    size = 1
    while size < n + max_lag:
        size <<= 1
    window = np.hanning(n)
    mic_w = mic_arr * window
    ref_w = ref_arr * window
    mic_f = np.fft.rfft(mic_w, size)
    ref_f = np.fft.rfft(ref_w, size)
    xcorr = np.fft.irfft(mic_f * np.conj(ref_f), size)
    # xcorr[lag] peaks when ref leads mic by lag samples.
    lags = np.concatenate([np.arange(0, max_lag + 1), np.arange(size - max_lag, size)])
    peak_idx = int(np.argmax(np.abs(xcorr[lags])))
    lag = int(lags[peak_idx])
    if lag > size // 2:
        lag -= size
    denom = float(np.linalg.norm(mic_w) * np.linalg.norm(ref_w))
    quality = (
        float(abs(xcorr[lags[peak_idx]])) / denom if denom > 1e-12 else 0.0
    )
    return max(0, lag), float(np.clip(quality, 0.0, 1.0))


class RefDelayLine:
    """Buffers recent ref samples to produce ref aligned with the mic timeline.

    With ``offset > 0`` (echo lags the reference), ``get(n)`` returns the
    ``n`` ref samples ending ``offset`` samples before the newest buffered
    sample. Returns ``None`` until enough history exists.
    """

    def __init__(self, offset_samples: int, max_history_ms: int = 500, sample_rate: int = 16000) -> None:
        if offset_samples < 0:
            raise ValueError("offset_samples must be non-negative")
        self._offset = int(offset_samples)
        self._capacity = max(1, max_history_ms * sample_rate // 1000) + self._offset
        self._buf = np.zeros(0, dtype=np.float32)

    @property
    def offset_samples(self) -> int:
        return self._offset

    def push(self, samples: np.ndarray) -> None:
        arr = np.asarray(samples, dtype=np.float32)
        if arr.ndim != 1:
            raise ValueError("RefDelayLine accepts mono 1-D audio only")
        self._buf = np.concatenate([self._buf, arr])
        excess = self._buf.size - self._capacity
        if excess > 0:
            self._buf = self._buf[excess:]

    def reset(self) -> None:
        self._buf = np.zeros(0, dtype=np.float32)

    def get(self, n_samples: int) -> Optional[np.ndarray]:
        end = self._buf.size - self._offset
        start = end - int(n_samples)
        if start < 0:
            return None
        return self._buf[start:end].copy()


def _echo_activity(
    mic: np.ndarray,
    ref: Optional[np.ndarray],
    tts_active: bool,
    corr_threshold: float,
) -> Tuple[bool, float]:
    """Shared ``echo_active`` estimator: residual echo strongly correlated
    with the reference marks the frame as echo-risky (engine gates VAD and
    voiceprint evidence on this)."""
    mic_arr = np.asarray(mic, dtype=np.float64)
    if ref is None:
        return bool(tts_active), (1.0 if tts_active else 0.0)
    ref_arr = np.asarray(ref, dtype=np.float64)
    if ref_arr.shape != mic_arr.shape:
        return bool(tts_active), 0.0
    ref_rms = float(np.sqrt(np.mean(ref_arr * ref_arr))) if ref_arr.size else 0.0
    if ref_rms < _SILENCE_RMS:
        return False, 0.0
    mic_rms = float(np.sqrt(np.mean(mic_arr * mic_arr)))
    if mic_rms < _SILENCE_RMS:
        return False, 0.0
    denom = float(np.sqrt(float(np.dot(mic_arr, mic_arr)) * float(np.dot(ref_arr, ref_arr))))
    corr = float(np.dot(mic_arr, ref_arr)) / max(denom, 1e-18)
    corr = float(np.clip(abs(corr), 0.0, 1.0))
    return bool(corr >= corr_threshold), corr


def _to_int16(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    return np.clip(
        np.round(np.clip(arr, -1.0, 1.0) * 32767.0), -32768, 32767
    ).astype(np.int16)


def _from_int16(audio: np.ndarray) -> np.ndarray:
    return (np.asarray(audio, dtype=np.float32) / 32767.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Speex AEC (RK3566 default): ctypes libspeexdsp
# ---------------------------------------------------------------------------
class SpeexAecBackend:
    """Frequency-domain NLMS AEC via libspeexdsp.

    ``mic`` chunks must be multiples of ``frame_samples``; ``ref`` must have
    the same length. Output length always equals input length.
    """

    _LIB_NAMES = ("libspeexdsp.so.1", "libspeexdsp.so", "speexdsp.dll")

    def __init__(self, config: Optional[AecDeviceConfig] = None) -> None:
        cfg = config or AecDeviceConfig()
        self.config = cfg
        self.frame_samples = max(1, cfg.frame_ms * cfg.sample_rate // 1000)
        self._filter_length = max(self.frame_samples, cfg.echo_tail_ms * cfg.sample_rate // 1000)
        self._corr_threshold = float(cfg.corr_threshold)
        try:
            self._lib = self._load_lib()
        except OSError as exc:
            raise BackendUnavailableError(f"libspeexdsp not available: {exc}") from exc
        lib = self._lib
        try:
            lib.speex_echo_state_init.restype = ctypes.c_void_p
            lib.speex_echo_state_init.argtypes = [ctypes.c_int, ctypes.c_int]
            lib.speex_echo_cancellation.restype = None
            lib.speex_echo_cancellation.argtypes = [
                ctypes.c_void_p,
                np.ctypeslib.ndpointer(dtype=np.int16, ndim=1, flags="C_CONTIGUOUS"),
                np.ctypeslib.ndpointer(dtype=np.int16, ndim=1, flags="C_CONTIGUOUS"),
                np.ctypeslib.ndpointer(dtype=np.int16, ndim=1, flags="C_CONTIGUOUS"),
            ]
            lib.speex_echo_state_reset.restype = None
            lib.speex_echo_state_reset.argtypes = [ctypes.c_void_p]
            lib.speex_echo_state_destroy.restype = None
            lib.speex_echo_state_destroy.argtypes = [ctypes.c_void_p]
        except AttributeError as exc:
            raise BackendUnavailableError(f"libspeexdsp missing symbol: {exc}") from exc
        self._state = lib.speex_echo_state_init(self.frame_samples, self._filter_length)
        if not self._state:
            raise BackendUnavailableError("speex_echo_state_init failed")
        self._in = np.zeros(self.frame_samples, dtype=np.int16)
        self._ref = np.zeros(self.frame_samples, dtype=np.int16)
        self._out = np.zeros(self.frame_samples, dtype=np.int16)
        self._lock = threading.Lock()

    @classmethod
    def _load_lib(cls):
        for name in cls._LIB_NAMES:
            path = ctypes.util.find_library(name)
            try:
                return ctypes.CDLL(path or name)
            except OSError:
                continue
        raise OSError(f"none of {cls._LIB_NAMES} loadable")

    @classmethod
    def is_available(cls) -> bool:
        try:
            cls._load_lib()
            return True
        except OSError:
            return False

    def process(
        self,
        mic: np.ndarray,
        ref: Optional[np.ndarray],
        tts_active: bool,
        sample_rate: int,
    ) -> object:
        from ..types import AecResult

        mic_arr = np.asarray(mic, dtype=np.float32)
        if mic_arr.ndim != 1 or mic_arr.size == 0:
            raise ValueError("mic must be a non-empty 1-D array")
        if mic_arr.size % self.frame_samples != 0:
            raise ValueError(f"mic length must be a multiple of {self.frame_samples}")
        if sample_rate != self.config.sample_rate:
            raise ValueError(f"sample_rate must be {self.config.sample_rate}")

        if ref is None or self._state is None:
            active = bool(tts_active)
            return AecResult(
                clean=mic_arr.copy(), echo_active=active, echo_probability=1.0 if active else 0.0, erle_db=0.0
            )
        ref_arr = np.asarray(ref, dtype=np.float32)
        if ref_arr.shape != mic_arr.shape:
            raise ValueError("ref must be 1-D with the same length as mic")

        n_frames = mic_arr.size // self.frame_samples
        clean = np.empty_like(mic_arr)
        with self._lock:
            for i in range(n_frames):
                s = i * self.frame_samples
                self._in[:] = _to_int16(mic_arr[s : s + self.frame_samples])
                self._ref[:] = _to_int16(ref_arr[s : s + self.frame_samples])
                self._lib.speex_echo_cancellation(self._state, self._in, self._ref, self._out)
                clean[s : s + self.frame_samples] = _from_int16(self._out)
        echo_active, corr = _echo_activity(mic_arr, ref_arr, tts_active, self._corr_threshold)
        mic_energy = float(np.dot(mic_arr, mic_arr))
        res_energy = float(np.dot(clean, clean))
        erle = (
            10.0 * float(np.log10(max(mic_energy / max(res_energy, 1e-12), 1.0)))
            if mic_energy > 1e-18
            else 0.0
        )
        return AecResult(clean=clean, echo_active=echo_active, echo_probability=corr, erle_db=float(min(erle, 40.0)))

    def reset(self) -> None:
        if self._state:
            with self._lock:
                self._lib.speex_echo_state_reset(self._state)

    def close(self) -> None:
        if self._state:
            self._lib.speex_echo_state_destroy(self._state)
            self._state = None


# ---------------------------------------------------------------------------
# WebRTC AEC (RK3588 default): ctypes libwebrtc-audio-processing legacy C API
# ---------------------------------------------------------------------------
class WebrtcAecBackend:
    """WebRTC AEC via the legacy ``WebRtcAec_*`` C API of
    libwebrtc-audio-processing. Ref frames are pre-buffered with
    ``WebRtcAec_BufferFarend``; the fixed playback delay is passed as the
    ``delay`` hint (ms) on each ``Process`` call.
    """

    _LIB_NAMES = (
        "libwebrtc-audio-processing-1.so.1",
        "libwebrtc-audio-processing-1.so.0",
        "libwebrtc-audio-processing.so.0",
        "webrtc-audioprocessing.dll",
    )

    def __init__(self, config: Optional[AecDeviceConfig] = None) -> None:
        cfg = config or AecDeviceConfig()
        self.config = cfg
        self.frame_samples = max(1, cfg.frame_ms * cfg.sample_rate // 1000)
        self._corr_threshold = float(cfg.corr_threshold)
        self._delay_ms = int(cfg.playback_delay_ms)
        try:
            self._lib = self._load_lib()
        except OSError as exc:
            raise BackendUnavailableError(f"libwebrtc-audio-processing not available: {exc}") from exc
        lib = self._lib
        try:
            lib.WebRtcAec_Create.restype = ctypes.c_int
            lib.WebRtcAec_Create.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
            lib.WebRtcAec_Init.restype = ctypes.c_int
            lib.WebRtcAec_Init.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
            lib.WebRtcAec_BufferFarend.restype = ctypes.c_int
            lib.WebRtcAec_BufferFarend.argtypes = [
                ctypes.c_void_p,
                np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
                ctypes.c_int,
            ]
            lib.WebRtcAec_Process.restype = ctypes.c_int
            lib.WebRtcAec_Process.argtypes = [
                ctypes.c_void_p,
                np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
                ctypes.c_void_p,
                np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
            ]
            lib.WebRtcAec_Free.restype = None
            lib.WebRtcAec_Free.argtypes = [ctypes.c_void_p]
        except AttributeError as exc:
            raise BackendUnavailableError(f"webrtc-audio-processing missing C API symbol: {exc}") from exc
        self._handle = ctypes.c_void_p()
        if lib.WebRtcAec_Create(ctypes.byref(self._handle)) != 0 or not self._handle:
            raise BackendUnavailableError("WebRtcAec_Create failed")
        if lib.WebRtcAec_Init(self._handle, cfg.sample_rate, cfg.sample_rate) != 0:
            lib.WebRtcAec_Free(self._handle)
            self._handle = ctypes.c_void_p()
            raise BackendUnavailableError("WebRtcAec_Init failed")
        self._ref_f = np.zeros(self.frame_samples, dtype=np.float32)
        self._in_f = np.zeros(self.frame_samples, dtype=np.float32)
        self._out_f = np.zeros(self.frame_samples, dtype=np.float32)
        self._lock = threading.Lock()

    @classmethod
    def _load_lib(cls):
        for name in cls._LIB_NAMES:
            path = ctypes.util.find_library(name)
            try:
                return ctypes.CDLL(path or name)
            except OSError:
                continue
        raise OSError(f"none of {cls._LIB_NAMES} loadable")

    @classmethod
    def is_available(cls) -> bool:
        try:
            cls._load_lib()
            return True
        except OSError:
            return False

    def process(
        self,
        mic: np.ndarray,
        ref: Optional[np.ndarray],
        tts_active: bool,
        sample_rate: int,
    ) -> object:
        from ..types import AecResult

        mic_arr = np.asarray(mic, dtype=np.float32)
        if mic_arr.ndim != 1 or mic_arr.size == 0:
            raise ValueError("mic must be a non-empty 1-D array")
        if mic_arr.size % self.frame_samples != 0:
            raise ValueError(f"mic length must be a multiple of {self.frame_samples}")
        if sample_rate != self.config.sample_rate:
            raise ValueError(f"sample_rate must be {self.config.sample_rate}")

        if ref is None or not self._handle:
            active = bool(tts_active)
            return AecResult(
                clean=mic_arr.copy(), echo_active=active, echo_probability=1.0 if active else 0.0, erle_db=0.0
            )
        ref_arr = np.asarray(ref, dtype=np.float32)
        if ref_arr.shape != mic_arr.shape:
            raise ValueError("ref must be 1-D with the same length as mic")

        n_frames = mic_arr.size // self.frame_samples
        clean = np.empty_like(mic_arr)
        with self._lock:
            for i in range(n_frames):
                s = i * self.frame_samples
                np.copyto(self._ref_f, ref_arr[s : s + self.frame_samples])
                if self._lib.WebRtcAec_BufferFarend(self._handle, self._ref_f, self.frame_samples) != 0:
                    clean[s : s + self.frame_samples] = mic_arr[s : s + self.frame_samples]
                    continue
                np.copyto(self._in_f, mic_arr[s : s + self.frame_samples])
                status = self._lib.WebRtcAec_Process(
                    self._handle,
                    self._in_f,
                    None,
                    self._out_f,
                    None,
                    self.frame_samples,
                    self._delay_ms,
                    0,
                )
                if status != 0:
                    clean[s : s + self.frame_samples] = mic_arr[s : s + self.frame_samples]
                else:
                    clean[s : s + self.frame_samples] = self._out_f
        echo_active, corr = _echo_activity(mic_arr, ref_arr, tts_active, self._corr_threshold)
        mic_energy = float(np.dot(mic_arr, mic_arr))
        res_energy = float(np.dot(clean, clean))
        erle = (
            10.0 * float(np.log10(max(mic_energy / max(res_energy, 1e-12), 1.0)))
            if mic_energy > 1e-18
            else 0.0
        )
        return AecResult(clean=clean, echo_active=echo_active, echo_probability=corr, erle_db=float(min(erle, 40.0)))

    def reset(self) -> None:
        if self._handle:
            self._lib.WebRtcAec_Free(self._handle)
            self._handle = ctypes.c_void_p()
            handle = ctypes.c_void_p()
            self._lib.WebRtcAec_Create(ctypes.byref(handle))
            self._handle = handle
            self._lib.WebRtcAec_Init(self._handle, self.config.sample_rate, self.config.sample_rate)

    def close(self) -> None:
        if self._handle:
            self._lib.WebRtcAec_Free(self._handle)
            self._handle = ctypes.c_void_p()


# ---------------------------------------------------------------------------
# RKNN neural AEC (RK3566/RK3588 enhancement): rknnlite stateful inference
# ---------------------------------------------------------------------------
class RknnAecBackend:
    """Neural AEC on the RKNN NPU. The .rknn model contract:

    * inputs: ``[mic_frame(float32,1,D), ref_frame(float32,1,D), state...]``
    * outputs: ``[clean_frame(float32,1,D), new_state...]``

    State tensors (e.g. GRU hidden state of a DTLN-style model) are fed back
    verbatim between frames, so no RNN state lives in this wrapper.
    """

    _CORE_MASKS = {
        "npu0": 1 << 0,
        "npu1": 1 << 1,
        "npu2": 1 << 2,
        "npu3": 1 << 3,
    }

    def __init__(self, config: Optional[AecDeviceConfig] = None) -> None:
        cfg = config or AecDeviceConfig()
        self.config = cfg
        self.frame_samples = max(1, cfg.frame_ms * cfg.sample_rate // 1000)
        self._corr_threshold = float(cfg.corr_threshold)
        if not cfg.rknn_model:
            raise BackendUnavailableError("rknn_model path is required")
        if not os.path.isfile(cfg.rknn_model):
            raise BackendUnavailableError(f"rknn model not found: {cfg.rknn_model}")
        if not cfg.rknn_state_shape:
            raise BackendUnavailableError("rknn_state_shape is required for stateful models")
        try:
            from rknnlite.api import RKNNLite  # noqa: PLC0415
        except ImportError as exc:
            raise BackendUnavailableError(f"rknnlite not available: {exc}") from exc
        self._RKNNLite = RKNNLite
        self._core_mask = self._resolve_core_mask(cfg.rknn_core_mask)
        self._rknn = RKNNLite()
        if self._rknn.load_rknn(cfg.rknn_model) != 0:
            raise BackendUnavailableError(f"load_rknn failed: {cfg.rknn_model}")
        kwargs = {}
        if self._core_mask is not None:
            kwargs["core_mask"] = self._core_mask
        if self._rknn.init_runtime(**kwargs) != 0:
            raise BackendUnavailableError("rknn init_runtime failed")
        self._state = np.zeros(cfg.rknn_state_shape, dtype=np.float32)
        self._lock = threading.Lock()

    @classmethod
    def _resolve_core_mask(cls, name: str):
        if name == "auto":
            return None
        if name not in cls._CORE_MASKS:
            raise ValueError(f"unknown rknn_core_mask: {name}")
        return cls._CORE_MASKS[name]

    def process(
        self,
        mic: np.ndarray,
        ref: Optional[np.ndarray],
        tts_active: bool,
        sample_rate: int,
    ) -> object:
        from ..types import AecResult

        mic_arr = np.asarray(mic, dtype=np.float32)
        if mic_arr.ndim != 1 or mic_arr.size == 0:
            raise ValueError("mic must be a non-empty 1-D array")
        if mic_arr.size % self.frame_samples != 0:
            raise ValueError(f"mic length must be a multiple of {self.frame_samples}")
        if sample_rate != self.config.sample_rate:
            raise ValueError(f"sample_rate must be {self.config.sample_rate}")

        if ref is None:
            active = bool(tts_active)
            return AecResult(
                clean=mic_arr.copy(), echo_active=active, echo_probability=1.0 if active else 0.0, erle_db=0.0
            )
        ref_arr = np.asarray(ref, dtype=np.float32)
        if ref_arr.shape != mic_arr.shape:
            raise ValueError("ref must be 1-D with the same length as mic")

        n_frames = mic_arr.size // self.frame_samples
        clean = np.empty_like(mic_arr)
        with self._lock:
            for i in range(n_frames):
                s = i * self.frame_samples
                frame = mic_arr[s : s + self.frame_samples].reshape(1, -1)
                ref_frame = ref_arr[s : s + self.frame_samples].reshape(1, -1)
                outputs = self._rknn.inference(inputs=[frame, ref_frame, self._state])
                clean[s : s + self.frame_samples] = np.asarray(outputs[0]).reshape(-1)
                self._state = np.asarray(outputs[1], dtype=np.float32)
        echo_active, corr = _echo_activity(mic_arr, ref_arr, tts_active, self._corr_threshold)
        mic_energy = float(np.dot(mic_arr, mic_arr))
        res_energy = float(np.dot(clean, clean))
        erle = (
            10.0 * float(np.log10(max(mic_energy / max(res_energy, 1e-12), 1.0)))
            if mic_energy > 1e-18
            else 0.0
        )
        return AecResult(clean=clean, echo_active=echo_active, echo_probability=corr, erle_db=float(min(erle, 40.0)))

    def reset(self) -> None:
        self._state = np.zeros(self.config.rknn_state_shape, dtype=np.float32)


# ---------------------------------------------------------------------------
# Pass-through (mic-array module with hardware AEC)
# ---------------------------------------------------------------------------
class PassThroughAecBackend:
    """For microphone-array modules that already run AEC in hardware.

    Audio passes through untouched; ``echo_active`` keeps the engine contract
    via the shared correlation estimator.
    """

    def __init__(self, config: Optional[AecDeviceConfig] = None) -> None:
        cfg = config or AecDeviceConfig()
        self.config = cfg
        self._corr_threshold = float(cfg.corr_threshold)

    def process(
        self,
        mic: np.ndarray,
        ref: Optional[np.ndarray],
        tts_active: bool,
        sample_rate: int,
    ) -> object:
        from ..types import AecResult

        mic_arr = np.asarray(mic, dtype=np.float32)
        if mic_arr.ndim != 1 or mic_arr.size == 0:
            raise ValueError("mic must be a non-empty 1-D array")
        echo_active, corr = _echo_activity(mic_arr, ref, tts_active, self._corr_threshold)
        if echo_active and ref is not None:
            ref_arr = np.asarray(ref, dtype=np.float64)
            mic64 = np.asarray(mic, dtype=np.float64)
            ref_rms = float(np.sqrt(np.mean(ref_arr * ref_arr)))
            mic_rms = float(np.sqrt(np.mean(mic64 * mic64)))
            erle = 20.0 * float(np.log10(max(mic_rms / max(ref_rms, 1e-12), 1e-12)))
        else:
            erle = 0.0
        return AecResult(clean=mic_arr.copy(), echo_active=echo_active, echo_probability=corr, erle_db=float(np.clip(erle, 0.0, 40.0)))

    def reset(self) -> None:
        return None


# ---------------------------------------------------------------------------
# Alignment wrapper
# ---------------------------------------------------------------------------
class AlignmentAecBackend:
    """Delays the TTS-tapped reference by ``alignment_offset_samples`` before
    handing it to the inner backend. With ``offset=0`` this is a no-op.
    Insufficient history (first chunks) yields ``ref=None`` so the engine's
    existing half-duplex gating applies until alignment is warm.
    """

    def __init__(self, inner: object, config: Optional[AecDeviceConfig] = None) -> None:
        cfg = config or AecDeviceConfig()
        self._inner = inner
        self._delay_line = RefDelayLine(
            max(0, cfg.alignment_offset_samples), sample_rate=cfg.sample_rate
        )

    @property
    def offset_samples(self) -> int:
        return self._delay_line.offset_samples

    def process(
        self,
        mic: np.ndarray,
        ref: Optional[np.ndarray],
        tts_active: bool,
        sample_rate: int,
    ) -> object:
        if ref is not None:
            self._delay_line.push(ref)
        aligned = self._delay_line.get(np.asarray(mic).shape[0])
        return self._inner.process(mic, aligned, tts_active, sample_rate)

    def reset(self) -> None:
        self._delay_line.reset()
        self._inner.reset()


# ---------------------------------------------------------------------------
# SoC detection / backend factory
# ---------------------------------------------------------------------------
def detect_soc() -> Optional[str]:
    """Return 'rk3566'/'rk3568'/'rk3588'/... from the device tree, or None."""
    dt_path = "/proc/device-tree/compatible"
    try:
        with open(dt_path, "rb") as fh:
            data = fh.read().decode("utf-8", errors="replace")
    except OSError:
        return None
    for entry in data.split("\0"):
        for soc in ("rk3566", "rk3568", "rk3562", "rk3576", "rk3588"):
            if entry.strip() == f"rockchip,{soc}" or soc in entry:
                return soc
    return None


def _soc_default_chain(soc: Optional[str]) -> List[str]:
    if soc == "rk3588" or soc == "rk3576":
        return ["aec3", "speex", "passthrough"]
    if soc in ("rk3566", "rk3568", "rk3562"):
        return ["speex", "passthrough"]
    return ["speex", "passthrough"]


def _construct(name: str, config: AecDeviceConfig):
    if name == "speex":
        return SpeexAecBackend(config)
    if name == "aec3":
        return WebrtcAecBackend(config)
    if name == "rknn":
        return RknnAecBackend(config)
    if name == "passthrough":
        return PassThroughAecBackend(config)
    if name == "loopback":
        return LoopbackAec()
    raise ValueError(f"unknown aec backend: {name}")


def create_aec_backend(config: Optional[AecDeviceConfig] = None):
    """Build the device AEC with the documented fallback chain.

    Precedence: explicit ``config.backend`` / ``RVI_AEC_BACKEND`` env →
    SoC-derived defaults → ``LoopbackAec`` (simulation) as last resort.
    The returned backend is wrapped in ``AlignmentAecBackend`` when a
    non-zero ``alignment_offset_samples`` is configured.
    """
    cfg = config or AecDeviceConfig()
    soc = cfg.soc or detect_soc()
    requested = cfg.backend or os.environ.get("RVI_AEC_BACKEND", "").strip().lower()
    if requested and requested not in _BACKEND_NAMES:
        raise ValueError(f"unknown RVI_AEC_BACKEND value: {requested}")
    chain: List[str] = []
    if requested:
        chain.append(requested)
    chain.extend(name for name in _soc_default_chain(soc) if name not in chain)
    chain.append("loopback")

    inner = None
    errors: List[str] = []
    for name in chain:
        try:
            inner = _construct(name, cfg)
            break
        except (BackendUnavailableError, ValueError) as exc:
            errors.append(f"{name}: {exc}")
    if inner is None:
        raise BackendUnavailableError("all AEC backends failed: " + "; ".join(errors))
    if cfg.alignment_offset_samples > 0:
        return AlignmentAecBackend(inner, cfg)
    return inner
