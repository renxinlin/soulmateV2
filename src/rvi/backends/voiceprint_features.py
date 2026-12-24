"""Feature extraction for the local CAM++ ONNX voiceprint model.

The ONNX graph expects Kaldi-style 80-dim log-mel fbank features with
utterance-level mean normalisation (CMVN) and shape ``(1, T, 80)``.  This is
the same frontend used by sherpa-onnx for the 3D-Speaker CAM++ export.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .base import BackendUnavailableError


def _kaldi_fbank_module() -> Any:
    try:
        import kaldi_native_fbank as knf  # type: ignore
    except Exception as exc:  # pragma: no cover - environment dependent
        raise BackendUnavailableError(
            "CAM++ voiceprint feature extraction requires `kaldi-native-fbank`; "
            "install with `pip install kaldi-native-fbank`."
        ) from exc
    return knf


def campplus_fbank_features(audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    """Return ``(1, T, 80)`` float32 fbank features for CAM++.

    Args:
        audio: 1-D mono float32 waveform in [-1, 1].
        sample_rate: must be 16000 (CAM++ is fixed at 16 kHz).
    """
    if sample_rate != 16000:
        raise ValueError("CAM++ fbank expects sample_rate=16000")
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("audio must be a non-empty 1-D array")
    if not np.all(np.isfinite(arr)):
        raise ValueError("audio contains non-finite samples")
    knf = _kaldi_fbank_module()
    opts = knf.FbankOptions()
    opts.frame_opts.samp_freq = 16000
    opts.frame_opts.dither = 0.0
    opts.frame_opts.window_type = "povey"
    opts.frame_opts.snip_edges = True
    opts.mel_opts.num_bins = 80
    extractor = knf.OnlineFbank(opts)
    # Kaldi fbank expects 16-bit-range samples; CMVN makes scale mostly
    # irrelevant, but multiplying by 32768 matches the reference export.
    extractor.accept_waveform(16000, (arr * 32768.0).astype(np.float32))
    extractor.input_finished()
    n_frames = int(extractor.num_frames_ready)
    if n_frames <= 0:
        raise ValueError("audio is too short to extract CAM++ fbank frames")
    frames = np.stack([extractor.get_frame(i) for i in range(n_frames)])
    frames = frames.astype(np.float32)
    frames -= frames.mean(axis=0, keepdims=True)
    return frames[None, :, :]


__all__ = ["campplus_fbank_features"]
