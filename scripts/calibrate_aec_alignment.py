"""Calibrate the AEC ref->mic alignment offset from a recorded pulse pair.

Usage (on the K11C board, after wiring the TTS tap):

    # 1. Play a calibration pulse through the TTS path while recording:
    #    mic.wav  — microphone capture (16 kHz mono float32/PCM16)
    #    ref.wav  — TTS tap PCM for the same interval
    python scripts/calibrate_aec_alignment.py mic.wav ref.wav

    # 2. Put the printed offset into the engine device config:
    #    AecDeviceConfig(alignment_offset_samples=<printed>)
"""

from __future__ import annotations

import argparse
import struct
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rvi.backends.aec_device import estimate_alignment_offset  # noqa: E402


def read_wav_mono(path: str) -> tuple[int, np.ndarray]:
    with wave.open(path, "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        width = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if n_channels != 1:
        raise SystemExit(f"{path}: expected mono, got {n_channels} channels")
    if width == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32767.0
    elif width == 4:
        data = np.frombuffer(raw, dtype=np.float32)
    else:
        raise SystemExit(f"{path}: unsupported sample width {width * 8} bits")
    return sr, data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mic_wav", help="recorded microphone wav (mono)")
    parser.add_argument("ref_wav", help="recorded TTS tap wav (mono, same rate)")
    parser.add_argument("--max-delay-ms", type=int, default=200)
    args = parser.parse_args()

    sr_mic, mic = read_wav_mono(args.mic_wav)
    sr_ref, ref = read_wav_mono(args.ref_wav)
    if sr_mic != sr_ref:
        raise SystemExit(f"sample rates differ: mic={sr_mic} ref={sr_ref}")

    offset, quality = estimate_alignment_offset(mic, ref, sr_mic, args.max_delay_ms)
    print(f"sample_rate             : {sr_mic}")
    print(f"alignment_offset_samples: {offset}")
    print(f"alignment_offset_ms     : {offset * 1000.0 / sr_mic:.2f}")
    print(f"peak_quality            : {quality:.3f}")
    if quality < 0.5:
        print("WARNING: low correlation peak — re-run the pulse in a quiet scene")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
