"""WeSep Online BSRNN target-speaker-extraction adapter.

The upstream WeSep repository marks Online BSRNN as a research preview and
does not ship a stable Python inference class.  This module therefore supports
two runner styles:

* an injected callable ``runner(audio, cue) -> np.ndarray`` (used by tests and
  host-provided exported models), and
* a project-local ONNX runner (``yaleh/wesep-bsrnn-ecapa-onnx`` conversion,
  ``models/tse/wesep-bsrnn-ecapa-onnx/model.onnx``) that accepts a mixture and
  a raw reference waveform.  Because the engine-facing contract passes a
  speaker-embedding cue, the local runner matches the cue against registered
  reference audios using the configured voiceprint backend.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np

from ..models import require_model_file
from ..types import TseCapability
from .base import BackendUnavailableError

# Local CAM++ CPU smoke measured same-speaker cosine ~0.667 and different
# speaker ~0.067; 0.50 accepts cross-utterance same-speaker voiceprints while
# still rejecting unrelated cues. Exact registry-template cues match at 1.0.
# Calibrate on target-device audio before release (docs/06 section 8).
_DEFAULT_MIN_CUE_SIMILARITY = 0.50
_REF_MIN_SAMPLES = 3 * 16000
_REF_MAX_SAMPLES = 10 * 16000
_MIXTURE_MAX_SAMPLES = 60 * 16000


def _unit(vec: np.ndarray) -> Optional[np.ndarray]:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return None
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-8:
        return None
    return (arr / norm).astype(np.float32)


class WesepOnnxRunner:
    """Local ONNX WeSep BSRNN+ECAPA runner with a reference-audio bank."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        voiceprint: Any = None,
        min_similarity: float = _DEFAULT_MIN_CUE_SIMILARITY,
        providers: Optional[Sequence[str]] = None,
        session: Any = None,
    ) -> None:
        if model_path is None:
            try:
                model_path = str(require_model_file("tse", "model.onnx"))
            except FileNotFoundError as exc:
                raise BackendUnavailableError(str(exc)) from exc
        self.model_path = str(model_path)
        self._voiceprint = voiceprint
        self.min_similarity = float(min_similarity)
        if not (0.0 < self.min_similarity <= 1.0):
            raise ValueError("min_similarity must be in (0, 1]")
        self._providers = list(providers) if providers else ["CPUExecutionProvider"]
        self._session = session
        self._references: List[Tuple[np.ndarray, np.ndarray, str]] = []
        self._ref_lock = threading.RLock()

    # ---- model -----------------------------------------------------------
    def _ensure_session(self) -> Any:
        if self._session is not None:
            return self._session
        path = Path(self.model_path)
        if not path.is_file():
            raise BackendUnavailableError(
                f"local WeSep ONNX model is missing: {path}. Run "
                "`python3 scripts/download_models.py` to populate <project>/models."
            )
        try:
            import onnxruntime as ort  # type: ignore
        except Exception as exc:  # pragma: no cover - environment dependent
            raise BackendUnavailableError(
                "WeSep ONNX runner requires `onnxruntime`; install with "
                "`pip install onnxruntime`."
            ) from exc
        try:
            self._session = ort.InferenceSession(
                str(path), providers=self._providers
            )
        except Exception as exc:  # pragma: no cover
            raise BackendUnavailableError(
                f"failed to load WeSep ONNX model {path!r}: {exc}"
            ) from exc
        return self._session

    # ---- reference bank --------------------------------------------------
    @staticmethod
    def _fit_reference(reference: np.ndarray) -> np.ndarray:
        arr = np.asarray(reference, dtype=np.float32)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError("reference audio must be a non-empty 1-D array")
        if not np.all(np.isfinite(arr)):
            raise ValueError("reference audio contains non-finite samples")
        if arr.size > _REF_MAX_SAMPLES:
            arr = arr[:_REF_MAX_SAMPLES]
        if arr.size < _REF_MIN_SAMPLES:
            arr = np.concatenate(
                [arr, np.zeros(_REF_MIN_SAMPLES - arr.size, dtype=np.float32)]
            )
        return np.asarray(arr, dtype=np.float32)

    def register_reference(
        self,
        reference_audio: np.ndarray,
        speaker_id: str = "",
        embedding: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Bind a reference waveform to an embedding cue.

        Returns the normalized cue embedding stored in the bank.
        """
        ref = self._fit_reference(reference_audio)
        if embedding is None:
            if self._voiceprint is None:
                raise BackendUnavailableError(
                    "register_reference requires a voiceprint backend to encode "
                    "the reference audio, or an explicit `embedding=` cue."
                )
            embedding = self._voiceprint.extract(ref, 16000)
        unit = _unit(np.asarray(embedding, dtype=np.float32))
        if unit is None:
            raise ValueError("reference cue embedding must be finite and non-zero")
        with self._ref_lock:
            self._references.append((unit, ref.copy(), str(speaker_id)))
        return unit

    @property
    def reference_count(self) -> int:
        with self._ref_lock:
            return len(self._references)

    def reference_speakers(self) -> List[str]:
        with self._ref_lock:
            return sorted({speaker_id for _, _, speaker_id in self._references})

    def clear_references(self) -> None:
        with self._ref_lock:
            self._references.clear()

    def _match_reference(self, cue: np.ndarray) -> Tuple[np.ndarray, str, float]:
        with self._ref_lock:
            references = list(self._references)
        if not references:
            raise BackendUnavailableError(
                "WeSep ONNX runner has no registered reference audio for the "
                "target cue; call register_reference() for enrolled speakers."
            )
        unit = _unit(cue)
        if unit is None:
            raise ValueError("target cue must be finite and non-zero")
        best_score = -1.0
        best: Optional[Tuple[np.ndarray, str]] = None
        for ref_unit, ref_audio, speaker_id in references:
            if ref_unit.shape != unit.shape:
                raise ValueError(
                    "target cue dimension mismatch with registered reference: "
                    f"{unit.shape} vs {ref_unit.shape}"
                )
            score = float(np.dot(ref_unit, unit))
            if score > best_score:
                best_score = score
                best = (ref_audio, speaker_id)
        if best is None or best_score < self.min_similarity:
            raise BackendUnavailableError(
                "no registered reference audio matches the target cue "
                f"(best cosine={best_score:.3f} < {self.min_similarity:.3f})"
            )
        return best[0].copy(), best[1], best_score

    def match_reference(self, cue: np.ndarray) -> Tuple[str, float]:
        """Return ``(speaker_id, cosine)`` for the best registered reference."""
        _reference, speaker_id, score = self._match_reference(cue)
        return speaker_id, score

    def _lookup_reference(self, cue: np.ndarray) -> Tuple[np.ndarray, str]:
        reference, speaker_id, _score = self._match_reference(cue)
        return reference, speaker_id

    # ---- inference -------------------------------------------------------
    def __call__(self, audio: np.ndarray, cue: np.ndarray) -> np.ndarray:
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError("audio must be a non-empty 1-D array")
        if not np.all(np.isfinite(arr)):
            raise ValueError("audio contains non-finite samples")
        if arr.size > _MIXTURE_MAX_SAMPLES:
            raise ValueError("WeSep ONNX mixture input supports at most 60 s")
        reference, _speaker_id = self._lookup_reference(cue)
        session = self._ensure_session()
        inputs = session.get_inputs()
        if len(inputs) < 2:
            raise BackendUnavailableError(
                "WeSep ONNX model must expose mixture and reference inputs"
            )
        names = [item.name for item in inputs]
        mix_name = "mixture" if "mixture" in names else names[0]
        ref_name = "reference" if "reference" in names else names[1]
        feeds = {
            mix_name: np.ascontiguousarray(arr.reshape(1, -1), dtype=np.float32),
            ref_name: np.ascontiguousarray(reference.reshape(1, -1), dtype=np.float32),
        }
        outputs = session.run(None, feeds)
        if not outputs:
            raise ValueError("WeSep ONNX session returned no outputs")
        result = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
        if result.size != arr.size:
            raise ValueError(
                "WeSep ONNX output length mismatch: "
                f"{result.size} != {arr.size}"
            )
        if not np.all(np.isfinite(result)):
            raise ValueError("WeSep ONNX output contains non-finite samples")
        return result


class WesepOnlineBsrnnBackend:
    def __init__(
        self,
        runner: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
        sample_rate: int = 16000,
        model_path: Optional[str] = None,
        voiceprint: Any = None,
        min_cue_similarity: float = _DEFAULT_MIN_CUE_SIMILARITY,
        providers: Optional[Sequence[str]] = None,
    ) -> None:
        self._runner = runner
        self._reference_runner: Optional[WesepOnnxRunner] = None
        self.sample_rate = sample_rate
        if runner is None and model_path != "":
            path: Optional[str]
            if model_path is None:
                try:
                    path = str(require_model_file("tse", "model.onnx"))
                except FileNotFoundError:
                    path = None
            else:
                path = str(model_path)
            if path is not None:
                try:
                    self._reference_runner = WesepOnnxRunner(
                        model_path=path,
                        voiceprint=voiceprint,
                        min_similarity=min_cue_similarity,
                        providers=providers,
                    )
                    self._runner = self._reference_runner
                except BackendUnavailableError:
                    self._reference_runner = None

    def register_reference(
        self,
        reference_audio: np.ndarray,
        speaker_id: str = "",
        embedding: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Register a reference waveform for a speaker cue (local ONNX mode)."""
        if self._reference_runner is None:
            raise BackendUnavailableError(
                "local WeSep ONNX runner is not configured; register_reference "
                "is only available when the project-local model is loaded"
            )
        return self._reference_runner.register_reference(
            reference_audio, speaker_id=speaker_id, embedding=embedding
        )

    @property
    def reference_count(self) -> int:
        if self._reference_runner is None:
            return 0
        return self._reference_runner.reference_count

    def reference_speakers(self) -> List[str]:
        if self._reference_runner is None:
            return []
        return self._reference_runner.reference_speakers()

    def clear_references(self) -> None:
        if self._reference_runner is not None:
            self._reference_runner.clear_references()

    def match_reference(self, cue: np.ndarray) -> Tuple[str, float]:
        """Return ``(speaker_id, cosine)`` matched against the local reference bank."""
        if self._reference_runner is None:
            raise BackendUnavailableError(
                "local WeSep ONNX runner is not configured; match_reference "
                "requires the project-local reference bank"
            )
        return self._reference_runner.match_reference(cue)

    def capability(self) -> TseCapability:
        # The adapter extracts one target per call; the engine invokes it
        # sequentially per confirmed speaker.
        return TseCapability(
            max_targets=8,
            supports_batch=False,
            supports_quality_score=False,
        )

    def extract(
        self,
        audio: np.ndarray,
        target_cue: np.ndarray,
        sample_rate: int = 16000,
    ) -> np.ndarray:
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError("audio must be a non-empty 1-D array")
        if not np.all(np.isfinite(arr)):
            raise ValueError("audio contains non-finite samples")
        cue = np.asarray(target_cue, dtype=np.float32)
        if cue.ndim != 1 or cue.size == 0:
            raise ValueError("target_cue must be a non-empty 1-D array")
        if not np.all(np.isfinite(cue)):
            raise ValueError("target_cue contains non-finite values")
        if float(np.linalg.norm(cue)) <= 1e-8:
            raise ValueError("target_cue has near-zero norm")
        if sample_rate != self.sample_rate:
            raise ValueError(f"expected sample_rate={self.sample_rate}")
        if self._runner is None:
            raise BackendUnavailableError(
                "WeSep Online BSRNN runner is not configured. Export the "
                "streaming model and pass a callable `runner(audio, cue) -> "
                "np.ndarray`, or download the project-local ONNX model with "
                "`python3 scripts/download_models.py`."
            )
        out = self._runner(arr.copy(), cue.copy())
        result = np.asarray(out, dtype=np.float32)
        if result.ndim != 1 or result.shape != arr.shape:
            raise ValueError(
                "WeSep runner must return a 1-D array with the same length as input"
            )
        if not np.all(np.isfinite(result)):
            raise ValueError("WeSep runner returned non-finite samples")
        return result


__all__ = ["WesepOnnxRunner", "WesepOnlineBsrnnBackend"]
