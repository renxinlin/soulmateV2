"""Local CPU/GPU runner for the ClearerVoice-Studio MossFormer2 SS model.

The upstream repository ships inference code around the ``MossFormer2_SS_16K``
network but installs a large optional bundle of dependencies.  This module
vendors only the network architecture (``_mossformer2``) and reproduces the
official ``decode_one_audio_mossformer2_ss_16k`` flow: window padding,
optional segmented decoding and RMS matching of each separated source to the
mixture.

The torch checkpoint is expected at ``models/bss/mossformer2-ss-16k`` (see
``rvi.models``).  Loading is lazy so importing the package stays light.
"""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List, Optional

import numpy as np

from ..models import require_model_file
from .base import BackendUnavailableError

_DEFAULT_SAMPLE_RATE = 16000
_DEFAULT_DECODE_WINDOW = 2.0
_DEFAULT_ONE_TIME_DECODE_LENGTH = 2.0
_DEFAULT_NUM_SPKS = 2
_DEFAULT_ENCODER_KERNEL_SIZE = 16
_DEFAULT_ENCODER_EMBEDDING_DIM = 512
_DEFAULT_MOSSFORMER_SEQUENCE_DIM = 512
_DEFAULT_NUM_MOSSFORMER_LAYER = 24


class MossFormer2LocalRunner:
    """Callable ``runner(audio: np.ndarray) -> list[np.ndarray]``.

    The constructor validates that the checkpoint exists but defers building
    the network and loading weights until the first call.
    """

    def __init__(
        self,
        model_dir: Optional[str] = None,
        checkpoint: Optional[str] = None,
        sample_rate: int = _DEFAULT_SAMPLE_RATE,
        num_spks: int = _DEFAULT_NUM_SPKS,
        decode_window: float = _DEFAULT_DECODE_WINDOW,
        one_time_decode_length: float = _DEFAULT_ONE_TIME_DECODE_LENGTH,
        device: str = "cpu",
    ) -> None:
        if num_spks < 1:
            raise ValueError("num_spks must be positive")
        if decode_window <= 0 or one_time_decode_length <= 0:
            raise ValueError("decode_window and one_time_decode_length must be positive")
        self.sample_rate = int(sample_rate)
        self.num_spks = int(num_spks)
        self.decode_window = float(decode_window)
        self.one_time_decode_length = float(one_time_decode_length)
        self.device = str(device)
        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._torch: Any = None
        self._model: Any = None

        if checkpoint is None:
            if model_dir is None:
                try:
                    checkpoint = str(
                        require_model_file("bss", "last_best_checkpoint.pt")
                    )
                except FileNotFoundError as exc:
                    raise BackendUnavailableError(str(exc)) from exc
            else:
                checkpoint = str(
                    Path(model_dir).expanduser().resolve() / "last_best_checkpoint.pt"
                )
        self.checkpoint = str(checkpoint)
        if not Path(self.checkpoint).is_file():
            raise BackendUnavailableError(
                f"local MossFormer2 checkpoint is missing: {self.checkpoint}. "
                "Run `python3 scripts/download_models.py` to populate "
                "<project>/models (or set RVI_MODELS_DIR)."
            )

    # ---- model loading ---------------------------------------------------
    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            try:
                import torch  # type: ignore
            except Exception as exc:  # pragma: no cover - environment dependent
                raise BackendUnavailableError(
                    "MossFormer2 local runner requires `torch`; install with "
                    "`pip install torch`."
                ) from exc
            try:
                from ._mossformer2.mossformer2 import MossFormer2_SS_16K
            except Exception as exc:  # pragma: no cover
                raise BackendUnavailableError(
                    f"failed to import vendored MossFormer2 network: {exc}"
                ) from exc
            args = SimpleNamespace(
                num_spks=self.num_spks,
                encoder_kernel_size=_DEFAULT_ENCODER_KERNEL_SIZE,
                encoder_embedding_dim=_DEFAULT_ENCODER_EMBEDDING_DIM,
                mossformer_sequence_dim=_DEFAULT_MOSSFORMER_SEQUENCE_DIM,
                num_mossformer_layer=_DEFAULT_NUM_MOSSFORMER_LAYER,
                sampling_rate=self.sample_rate,
                one_time_decode_length=self.one_time_decode_length,
                decode_window=self.decode_window,
            )
            try:
                model = MossFormer2_SS_16K(args).model
                checkpoint = torch.load(
                    self.checkpoint,
                    map_location="cpu",
                    weights_only=False,
                )
                if isinstance(checkpoint, dict) and "model" in checkpoint:
                    pretrained = checkpoint["model"]
                else:
                    pretrained = checkpoint
                state = model.state_dict()
                loaded = 0
                for key, value in state.items():
                    for candidate in (key, "module." + key, key.replace("module.", "")):
                        source = pretrained.get(candidate) if hasattr(pretrained, "get") else None
                        if source is not None and tuple(source.shape) == tuple(value.shape):
                            state[key] = source
                            loaded += 1
                            break
                if loaded == 0:
                    raise BackendUnavailableError(
                        f"checkpoint {self.checkpoint!r} does not match the "
                        "MossFormer2_SS_16K state dict"
                    )
                model.load_state_dict(state)
                model.eval()
                if self.device != "cpu":
                    model.to(self.device)
            except BackendUnavailableError:
                raise
            except Exception as exc:  # pragma: no cover
                raise BackendUnavailableError(
                    f"failed to load MossFormer2 checkpoint {self.checkpoint!r}: {exc}"
                ) from exc
            self._torch = torch
            self._model = model
            return self._model

    # ---- decoding --------------------------------------------------------
    def _decode(self, model: Any, torch: Any, audio: np.ndarray) -> List[np.ndarray]:
        x = np.asarray(audio, dtype=np.float32).reshape(1, -1)
        original_len = int(x.shape[1])
        rms_input = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
        if rms_input <= 1e-8:
            return [np.zeros(original_len, dtype=np.float32) for _ in range(self.num_spks)]
        window = int(self.sample_rate * self.decode_window)
        stride = int(window * 0.75)
        t = int(x.shape[1])
        decode_do_segment = t > self.sample_rate * self.one_time_decode_length
        if t < window:
            x = np.concatenate([x, np.zeros((1, window - t), dtype=np.float32)], axis=1)
        elif t < window + stride:
            x = np.concatenate(
                [x, np.zeros((1, window + stride - t), dtype=np.float32)], axis=1
            )
        else:
            if (t - window) % stride != 0:
                padding = t - (t - window) // stride * stride
                x = np.concatenate([x, np.zeros((1, padding), dtype=np.float32)], axis=1)
        tensor = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        if self.device != "cpu":
            tensor = tensor.to(self.device)
        _, length = tensor.shape
        with torch.inference_mode():
            if decode_do_segment:
                outputs = np.zeros((self.num_spks, length), dtype=np.float32)
                give_up = (window - stride) // 2
                current_idx = 0
                while current_idx + window <= length:
                    segment = tensor[:, current_idx : current_idx + window]
                    seg_out = model(segment)
                    for spk in range(self.num_spks):
                        values = seg_out[spk][0, :].detach().cpu().numpy()
                        if current_idx == 0:
                            outputs[spk, current_idx : current_idx + window - give_up] = (
                                values[:-give_up]
                            )
                        else:
                            outputs[spk, current_idx + give_up : current_idx + window - give_up] = (
                                values[give_up:-give_up]
                            )
                    current_idx += stride
                result = [outputs[spk, :] for spk in range(self.num_spks)]
            else:
                raw = model(tensor)
                result = [
                    raw[spk][0, :].detach().cpu().numpy().astype(np.float32)
                    for spk in range(self.num_spks)
                ]
        trimmed: List[np.ndarray] = []
        for values in result:
            values = np.asarray(values, dtype=np.float32)[:original_len]
            rms_out = float(np.sqrt(np.mean(values.astype(np.float64) ** 2)))
            if rms_out > 1e-8:
                values = (values / rms_out * rms_input).astype(np.float32)
            else:
                values = np.zeros(original_len, dtype=np.float32)
            trimmed.append(values)
        return trimmed

    def __call__(self, audio: np.ndarray) -> List[np.ndarray]:
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError("audio must be a non-empty 1-D array")
        if not np.all(np.isfinite(arr)):
            raise ValueError("audio contains non-finite samples")
        model = self._ensure_model()
        with self._infer_lock:
            return self._decode(model, self._torch, arr.copy())


__all__ = ["MossFormer2LocalRunner"]
