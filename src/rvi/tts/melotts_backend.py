"""Lazy MeloTTS adapter for the optional TTS integration package.

Design notes / pending real-environment verification:
- Construction never imports ``melo`` or touches the network.
- The model directory must be provisioned locally (``TtsConfig.model_dir``,
  ``RVI_MODELS_DIR/tts/melotts`` or ``<repo>/models/tts/melotts``).
- MeloTTS native sample rate / streaming API / license still need to be
  verified on the target environment; native output is treated as non-streaming
  float32 mono and resampled to ``TtsRequest.sample_rate``.
"""

from __future__ import annotations

import inspect
import os
import tempfile
import threading
import wave
from pathlib import Path
from typing import Any, Iterator, Optional, Tuple

import numpy as np

from .audio import resample_linear, slice_samples
from .config import TtsConfig
from .types import (
    AudioChunk,
    AudioFormat,
    CancelToken,
    TtsAudio,
    TtsBackendError,
    TtsCancelledError,
    TtsError,
    TtsRequest,
    TtsUnavailableError,
    TtsVoice,
)


def _load_melo_tts_class():
    """Import MeloTTS lazily; separated for tests/monkeypatching."""

    try:
        from melo.api import TTS as _MeloTTS  # type: ignore
    except Exception as exc:  # pragma: no cover - depends on environment
        raise TtsUnavailableError(
            "MeloTTS is not installed; install it separately or use another "
            f"TtsBackend (import error: {exc})"
        ) from exc
    return _MeloTTS


def _read_wav_mono(path: str) -> Tuple[np.ndarray, int]:
    try:
        with wave.open(path, "rb") as handle:
            channels = handle.getnchannels()
            width = handle.getsampwidth()
            rate = handle.getframerate()
            frames = handle.getnframes()
            raw = handle.readframes(frames)
    except Exception as exc:
        raise TtsBackendError(f"failed to read MeloTTS wav output: {exc}") from exc
    if width == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    elif width == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise TtsBackendError(f"unsupported wav sample width: {width}")
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data.astype(np.float32), int(rate)


class MeloTtsBackend:
    """Local MeloTTS adapter with lazy loading and resampling/volume unify."""

    def __init__(
        self,
        config: Optional[TtsConfig] = None,
        *,
        model_dir: str = "",
        device: Optional[str] = None,
        tts_factory=None,
        native_sample_rate: int = 44100,
        name: str = "melotts",
    ) -> None:
        self._config = config or TtsConfig()
        if not isinstance(self._config, TtsConfig):
            raise TypeError("config must be a TtsConfig")
        self._model_dir_override = str(model_dir or "")
        self._device_override = device
        self._tts_factory = tts_factory
        if int(native_sample_rate) != native_sample_rate or native_sample_rate <= 0:
            raise ValueError("native_sample_rate must be a positive integer")
        self._native_sample_rate = int(native_sample_rate)
        self._name = str(name)
        self._impl: Any = None
        self._loaded = False
        self._infer_lock = threading.RLock()

    # ------------------------------------------------------------------
    # TtsBackend protocol
    # ------------------------------------------------------------------
    @property
    def name(self) -> str:
        return self._name

    @property
    def output_format(self) -> AudioFormat:
        return AudioFormat(
            sample_rate=self._native_sample_rate,
            channels=1,
            sample_dtype="float32",
        )

    @property
    def supports_streaming(self) -> bool:
        # MeloTTS native streaming API has not been verified; never claim it.
        return False

    def _resolve_model_dir(self, cfg: TtsConfig) -> Path:
        if self._model_dir_override.strip():
            return Path(self._model_dir_override).expanduser()
        if cfg.model_dir.strip():
            return Path(cfg.model_dir).expanduser()
        env = os.environ.get("RVI_MODELS_DIR", "").strip()
        if env:
            return Path(env).expanduser() / "tts" / "melotts"
        repo_root = Path(__file__).resolve().parents[3]
        return repo_root / "models" / "tts" / "melotts"

    def load(self, config: Optional[TtsConfig] = None) -> None:
        cfg = config or self._config
        if config is not None:
            if not isinstance(config, TtsConfig):
                raise TypeError("config must be a TtsConfig")
            self._config = config
        if self._loaded and self._impl is not None:
            return
        model_dir = self._resolve_model_dir(cfg)
        if self._tts_factory is None:
            try:
                exists = model_dir.is_dir()
            except Exception:
                exists = False
            if not exists:
                raise TtsUnavailableError(
                    "MeloTTS model directory not found: "
                    f"{model_dir}. Place local MeloTTS weights there or set "
                    "TtsConfig.model_dir / RVI_MODELS_DIR (no auto-download)."
                )
            try:
                if not any(model_dir.iterdir()):
                    raise TtsUnavailableError(
                        f"MeloTTS model directory is empty: {model_dir}"
                    )
            except TtsUnavailableError:
                raise
            except Exception as exc:
                raise TtsUnavailableError(
                    f"MeloTTS model directory is unreadable: {model_dir}: {exc}"
                ) from exc
            impl = self._instantiate_real(cfg)
        else:
            impl = self._instantiate_factory(cfg, model_dir)
        self._impl = impl
        self._loaded = True

    def _instantiate_real(self, cfg: TtsConfig):
        cls = _load_melo_tts_class()
        device = self._device_override or cfg.device
        try:
            try:
                return cls(language=cfg.language, device=device)
            except TypeError:
                return cls(cfg.language, device)
        except TtsError:
            raise
        except Exception as exc:  # pragma: no cover - environment dependent
            raise TtsUnavailableError(
                f"failed to initialize MeloTTS: {exc}"
            ) from exc

    def _instantiate_factory(self, cfg: TtsConfig, model_dir: Path):
        factory = self._tts_factory
        try:
            sig = inspect.signature(factory)
        except (TypeError, ValueError):
            sig = None
        if sig is None:
            try:
                return factory(cfg)
            except TypeError:
                return factory()
        params = list(sig.parameters.values())
        names = {p.name for p in params}
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
        if "config" in names:
            return factory(config=cfg)
        if names & {"model_dir", "device", "language"}:
            kwargs = {}
            if "model_dir" in names:
                kwargs["model_dir"] = str(model_dir)
            if "device" in names:
                kwargs["device"] = self._device_override or cfg.device
            if "language" in names:
                kwargs["language"] = cfg.language
            return factory(**kwargs)
        if has_var_kw and not any(
            p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
            for p in params
        ):
            return factory(config=cfg)
        if not params:
            return factory()
        return factory(cfg)

    def warmup(self) -> None:
        if not self._loaded:
            self.load(self._config)
        warmup_fn = getattr(self._impl, "warmup", None)
        if callable(warmup_fn):
            with self._infer_lock:
                try:
                    warmup_fn()
                except TtsError:
                    raise
                except Exception as exc:
                    raise TtsBackendError(f"MeloTTS warmup failed: {exc}") from exc

    def _voice_mapping(self) -> Optional[dict]:
        impl = self._impl
        if impl is None:
            return None
        mapping = None
        hps = getattr(impl, "hps", None)
        data = getattr(hps, "data", None) if hps is not None else None
        if data is not None:
            mapping = getattr(data, "spk2id", None)
        if not mapping:
            mapping = getattr(impl, "speaker_ids", None)
        if isinstance(mapping, dict) and mapping:
            return mapping
        return None

    def list_voices(self) -> Tuple[TtsVoice, ...]:
        mapping = self._voice_mapping()
        if mapping:
            voices = []
            for key in mapping:
                voices.append(
                    TtsVoice(
                        voice_id=str(key),
                        language=_language_from_voice(str(key)),
                        display_name=str(key),
                        sample_rate=self._native_sample_rate,
                    )
                )
            return tuple(voices)
        cfg = self._config
        vid = cfg.voice_id or cfg.language or "ZH"
        return (
            TtsVoice(
                voice_id=str(vid),
                language=str(cfg.language or ""),
                display_name=str(vid),
                sample_rate=self._native_sample_rate,
            ),
        )

    def _resolve_speaker(
        self, cfg: TtsConfig, request: TtsRequest
    ) -> Tuple[Any, str]:
        language = request.language or cfg.language
        voice_id = request.voice_id or cfg.voice_id
        mapping = self._voice_mapping()
        if mapping:
            if voice_id:
                for key, value in mapping.items():
                    if str(key) == str(voice_id) or str(key).upper() == str(
                        voice_id
                    ).upper():
                        return value, str(key)
                raise TtsBackendError(
                    f"unknown MeloTTS voice_id {voice_id!r}; available: "
                    f"{sorted(str(k) for k in mapping)}"
                )
            candidates = [language, f"{language.upper()}_MIX_EN", language.upper()]
            for cand in candidates:
                if not cand:
                    continue
                for key, value in mapping.items():
                    if str(key).upper() == str(cand).upper():
                        return value, str(key)
            if len(mapping) == 1:
                key, value = next(iter(mapping.items()))
                return value, str(key)
            raise TtsBackendError(
                f"unsupported MeloTTS language {language!r}; available: "
                f"{sorted(str(k) for k in mapping)}"
            )
        speaker = voice_id or language or cfg.language
        return speaker, str(speaker)

    def synthesize(
        self, request: TtsRequest, cancel: Optional[CancelToken] = None
    ) -> TtsAudio:
        if not isinstance(request, TtsRequest):
            raise TypeError("request must be a TtsRequest")
        if cancel is not None:
            cancel.raise_if_cancelled()
        if not self._loaded:
            self.load(self._config)
        cfg = self._config
        with self._infer_lock:
            if cancel is not None:
                cancel.raise_if_cancelled()
            speaker_id, _ = self._resolve_speaker(cfg, request)
            speed = request.speed if request.speed != 1.0 else cfg.speed
            volume = request.volume if request.volume != 1.0 else cfg.volume
            try:
                samples, rate = self._call_impl(request, speaker_id, speed, cancel)
            except TtsError:
                raise
            except Exception as exc:
                raise TtsBackendError(
                    f"MeloTTS synthesis failed: {exc}"
                ) from exc
            if cancel is not None:
                cancel.raise_if_cancelled()
            try:
                arr = np.asarray(samples, dtype=np.float32)
            except Exception as exc:
                raise TtsBackendError(
                    "MeloTTS returned invalid audio samples"
                ) from exc
            if arr.ndim != 1 or arr.size == 0:
                raise TtsBackendError(
                    "MeloTTS must return non-empty mono audio"
                )
            if not np.all(np.isfinite(arr)):
                raise TtsBackendError("MeloTTS audio contains non-finite samples")
            if int(rate) != int(request.sample_rate):
                arr = resample_linear(arr, int(rate), int(request.sample_rate))
            else:
                arr = np.array(arr, dtype=np.float32, copy=True)
            if arr.size == 0:
                raise TtsBackendError("MeloTTS produced empty audio")
            if not (0.0 <= volume <= 1.0):
                raise TtsBackendError(f"invalid volume: {volume}")
            if volume != 1.0:
                arr = (arr.astype(np.float32) * np.float32(volume)).astype(
                    np.float32
                )
            if not np.all(np.isfinite(arr)):
                raise TtsBackendError("MeloTTS audio contains non-finite samples")
            return TtsAudio(samples=arr, sample_rate=int(request.sample_rate))

    def stream(
        self, request: TtsRequest, cancel: Optional[CancelToken] = None
    ) -> Iterator[AudioChunk]:
        audio = self.synthesize(request, cancel=cancel)
        chunk_samples = max(
            1,
            int(
                round(
                    request.sample_rate * self._config.chunk_ms / 1000.0
                )
            ),
        )
        chunks = slice_samples(
            audio.samples,
            chunk_samples=chunk_samples,
            sample_rate=request.sample_rate,
            text_length=len(request.text),
        )
        for chunk in chunks:
            if cancel is not None:
                cancel.raise_if_cancelled()
            yield chunk

    def _call_impl(
        self,
        request: TtsRequest,
        speaker_id: Any,
        speed: float,
        cancel: Optional[CancelToken],
    ) -> Tuple[np.ndarray, int]:
        impl = self._impl
        if impl is None:
            raise TtsUnavailableError("MeloTTS backend is not loaded")
        synth_fn = getattr(impl, "synthesize", None)
        if callable(synth_fn):
            result = _invoke_flexible(
                synth_fn,
                (
                    (
                        (),
                        {
                            "text": request.text,
                            "speaker_id": speaker_id,
                            "speed": speed,
                        },
                    ),
                    (
                        (),
                        {
                            "text": request.text,
                            "speaker_id": speaker_id,
                        },
                    ),
                    ((), {"text": request.text}),
                ),
            )
            if cancel is not None:
                cancel.raise_if_cancelled()
            return _parse_synth_result(result, self._native_sample_rate)
        tts_to_file = getattr(impl, "tts_to_file", None)
        if callable(tts_to_file):
            fd, path = tempfile.mkstemp(suffix=".wav", prefix="rvi-tts-")
            os.close(fd)
            try:
                _invoke_flexible(
                    tts_to_file,
                    (
                        (
                            (request.text, speaker_id, path),
                            {"speed": speed},
                        ),
                        ((request.text, speaker_id, path), {}),
                    ),
                )
                if cancel is not None:
                    cancel.raise_if_cancelled()
                samples, rate = _read_wav_mono(path)
                return samples, rate
            finally:
                try:
                    os.unlink(path)
                except OSError:
                    pass
        raise TtsBackendError(
            "MeloTTS implementation exposes neither synthesize() nor tts_to_file()"
        )

    def close(self) -> None:
        with self._infer_lock:
            impl = self._impl
            self._impl = None
            self._loaded = False
        if impl is not None:
            close_fn = getattr(impl, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass


def _language_from_voice(voice: str) -> str:
    if not voice:
        return ""
    if "_" in voice:
        return voice.split("_", 1)[0]
    return voice


def _invoke_flexible(fn, options):
    last_error: Optional[BaseException] = None
    for args, kwargs in options:
        try:
            return fn(*args, **kwargs)
        except TypeError as exc:
            last_error = exc
            continue
    if last_error is not None:
        raise last_error
    raise TypeError("no invocation options provided")


def _parse_synth_result(
    result: Any, default_rate: int
) -> Tuple[np.ndarray, int]:
    if isinstance(result, tuple) and len(result) == 2:
        samples, rate = result
        return samples, int(rate)
    if isinstance(result, np.ndarray):
        return result, int(default_rate)
    if hasattr(result, "samples"):
        rate = int(getattr(result, "sample_rate", default_rate))
        return result.samples, rate
    try:
        return np.asarray(result, dtype=np.float32), int(default_rate)
    except Exception as exc:
        raise TtsBackendError(
            "unsupported MeloTTS synthesize() return type"
        ) from exc


__all__ = ["MeloTtsBackend"]
