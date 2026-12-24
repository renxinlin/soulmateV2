"""Generic ONNX voiceprint embedding adapter.

A ``feature_fn(audio, sample_rate) -> np.ndarray`` must be supplied (e.g. a
Kaldi-style fbank extractor). It should return a float array shaped
``(1, ...)`` matching the ONNX model input.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np

from ..models import require_model_file
from .base import BackendUnavailableError
from .voiceprint_features import campplus_fbank_features


class OnnxVoiceprintBackend:
    def __init__(
        self,
        model_path: Optional[str] = None,
        session: Any = None,
        feature_fn: Optional[Callable[[np.ndarray, int], np.ndarray]] = None,
        input_name: Optional[str] = None,
        sample_rate: int = 16000,
    ) -> None:
        using_default_local = model_path is None and session is None
        if using_default_local:
            try:
                model_path = str(
                    require_model_file(
                        "voiceprint",
                        "speech_campplus_sv_zh_en_16k-common_advanced.onnx",
                    )
                )
                if feature_fn is None:
                    feature_fn = campplus_fbank_features
            except FileNotFoundError:
                # Keep model_path None so extract() reports BackendUnavailableError.
                model_path = None
        self._model_path = model_path
        self._session = session
        self._feature_fn = feature_fn
        self._input_name = input_name
        self.sample_rate = sample_rate

    def _ensure_session(self) -> Any:
        if self._session is not None:
            return self._session
        if self._model_path is None:
            raise BackendUnavailableError(
                "OnnxVoiceprintBackend requires `model_path` or an injected "
                "onnxruntime session; the project-local CAM++ ONNX model is "
                "missing (run `python3 scripts/download_models.py`)."
            )
        try:
            import onnxruntime as ort  # type: ignore
        except Exception as exc:  # pragma: no cover - environment dependent
            raise BackendUnavailableError(
                "onnxruntime is not installed; install with `pip install onnxruntime`."
            ) from exc
        try:  # pragma: no cover
            self._session = ort.InferenceSession(
                self._model_path, providers=["CPUExecutionProvider"]
            )
        except Exception as exc:  # pragma: no cover
            raise BackendUnavailableError(
                f"failed to load ONNX voiceprint model {self._model_path!r}: {exc}"
            ) from exc
        return self._session

    def extract(self, audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError("audio must be a non-empty 1-D array")
        if not np.all(np.isfinite(arr)):
            raise ValueError("audio contains non-finite samples")
        if sample_rate != self.sample_rate:
            raise ValueError(f"expected sample_rate={self.sample_rate}")
        if self._feature_fn is None:
            raise BackendUnavailableError(
                "OnnxVoiceprintBackend requires a `feature_fn(audio, sample_rate)` "
                "callable matching the exported model."
            )
        session = self._ensure_session()
        feats = np.asarray(self._feature_fn(arr.copy(), sample_rate))
        if feats.dtype != np.float32:
            feats = feats.astype(np.float32)
        if feats.ndim == 0:
            raise ValueError("feature_fn must return at least a 1-D array")
        if self._input_name is not None:
            input_name = self._input_name
        else:
            inputs = session.get_inputs()
            if not inputs:
                raise BackendUnavailableError("ONNX session has no inputs")
            input_name = inputs[0].name
        outputs = session.run(None, {input_name: feats})
        if not outputs:
            raise ValueError("ONNX voiceprint session returned no outputs")
        embedding = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
        if embedding.size == 0:
            raise ValueError("ONNX voiceprint model returned an empty embedding")
        if not np.all(np.isfinite(embedding)):
            raise ValueError("ONNX voiceprint model returned non-finite values")
        return embedding


__all__ = ["OnnxVoiceprintBackend"]
