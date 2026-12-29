"""Deterministic simulation backends for GPU-less validation.

These backends validate orchestration, routing, degradation and concurrency.
They are NOT models and make no claims about real-world accuracy.

Synthetic voices occupy disjoint frequency bands so a pure-NumPy spectral
voiceprint can distinguish them and spectral masks can simulate TSE/BSS.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..audio import rms
from ..types import (
    AsrResult,
    BssCapability,
    BssSource,
    DiarizationResult,
    TseCapability,
)

SAMPLE_RATE = 16000
N_BANDS = 24
FMIN = 100.0
FMAX = 3900.0
N_FFT = 1024
HOP = 256

VOICE_FREQUENCIES: Dict[str, Tuple[float, ...]] = {
    "alice": (250.0, 350.0, 450.0),
    "bob": (900.0, 1050.0, 1200.0),
    "carol": (1700.0, 1900.0, 2100.0),
    "dave": (2500.0, 2800.0, 3100.0),
    "robot": (3400.0, 3600.0, 3800.0),
}


# ---------------------------------------------------------------------------
# Synthesis helpers
# ---------------------------------------------------------------------------
def synth_voice(
    voice: str | Sequence[float],
    duration_ms: int,
    sample_rate: int = SAMPLE_RATE,
    amplitude: float = 0.25,
    fade_ms: float = 5.0,
    start_sample: int = 0,
) -> np.ndarray:
    """Synthesize a deterministic multi-tone ``voice`` as float32 mono.

    ``voice`` is either a key of :data:`VOICE_FREQUENCIES` or a sequence of
    frequencies. Phases are derived from absolute sample positions so that
    consecutive segments of the same voice stay phase-continuous.
    """
    if isinstance(voice, str):
        if voice not in VOICE_FREQUENCIES:
            raise ValueError(f"unknown synthetic voice: {voice!r}")
        freqs: Sequence[float] = VOICE_FREQUENCIES[voice]
    else:
        freqs = tuple(float(f) for f in voice)
        if not freqs:
            raise ValueError("voice must contain at least one frequency")
    n = int(round(duration_ms * sample_rate / 1000.0))
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    t = (np.arange(n, dtype=np.float64) + float(start_sample)) / float(sample_rate)
    sig = np.zeros(n, dtype=np.float64)
    for f in freqs:
        if not (0.0 < f < sample_rate / 2.0):
            raise ValueError(f"frequency {f} Hz is outside (0, {sample_rate / 2})")
        sig += np.cos(2.0 * np.pi * f * t)
    sig *= amplitude / float(len(freqs))
    fade_n = int(round(fade_ms * sample_rate / 1000.0))
    if fade_n > 0 and n > 1:
        fade_n = min(fade_n, n // 2)
        if fade_n > 0:
            ramp = np.linspace(0.0, 1.0, fade_n, endpoint=False)
            sig[:fade_n] *= ramp
            sig[n - fade_n :] *= ramp[::-1]
    return sig.astype(np.float32)


def place_voice(
    buffer: np.ndarray,
    voice: str | Sequence[float],
    start_ms: float,
    end_ms: float,
    sample_rate: int = SAMPLE_RATE,
    amplitude: float = 0.25,
    fade_ms: float = 5.0,
) -> None:
    """Add a synthetic voice segment into ``buffer`` (in place, clipped)."""
    start = int(round(start_ms * sample_rate / 1000.0))
    end = int(round(end_ms * sample_rate / 1000.0))
    if end <= start:
        raise ValueError("end_ms must be greater than start_ms")
    if buffer.ndim != 1:
        raise ValueError("buffer must be mono 1-D")
    clip_end = min(end, buffer.size)
    if start >= clip_end:
        return
    duration_ms = (clip_end - start) * 1000.0 / float(sample_rate)
    seg = synth_voice(
        voice,
        duration_ms,
        sample_rate=sample_rate,
        amplitude=amplitude,
        fade_ms=fade_ms,
        start_sample=start,
    )
    if seg.size != clip_end - start:
        # Guard against float rounding in the ms -> samples conversion.
        fixed = np.zeros(clip_end - start, dtype=np.float32)
        n = min(seg.size, fixed.size)
        fixed[:n] = seg[:n]
        seg = fixed
    # Account for fades on a clipped tail by simply fading the placed segment.
    buffer[start:clip_end] += seg


def mix_voices(
    voices: Sequence[Tuple[str | Sequence[float], float]],
    duration_ms: int,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Sum ``(voice, amplitude)`` pairs over a buffer of ``duration_ms``."""
    n = int(round(duration_ms * sample_rate / 1000.0))
    out = np.zeros(n, dtype=np.float32)
    for voice, amplitude in voices:
        out += synth_voice(voice, duration_ms, sample_rate, amplitude=amplitude)
    return out


# ---------------------------------------------------------------------------
# Spectral features / STFT helpers
# ---------------------------------------------------------------------------
@lru_cache(maxsize=16)
def _band_setup(
    sample_rate: int, n_fft: int, n_bands: int, fmin: float, fmax: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    edges = np.linspace(fmin, fmax, n_bands + 1)
    band_idx = np.searchsorted(edges, freqs, side="right") - 1
    valid = (freqs >= fmin) & (freqs < fmax)
    band_idx = np.where(valid, band_idx, 0)
    band_idx = np.clip(band_idx, 0, n_bands - 1).astype(np.int64)
    band_matrix = np.zeros((n_bands, freqs.size), dtype=np.float64)
    for b in range(n_bands):
        band_matrix[b, valid & (band_idx == b)] = 1.0
    return freqs, edges, band_idx, valid, band_matrix


def _norm_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, norms, out=np.zeros_like(x), where=norms > 1e-8)


def _band_features(band_energy: np.ndarray) -> np.ndarray:
    """Log band energy, mean-centered per frame and L2-normalized."""
    log_e = np.log(np.maximum(band_energy, 0.0) + 1e-10)
    centered = log_e - log_e.mean(axis=-1, keepdims=True)
    return _norm_rows(centered)


@dataclass
class _Stft:
    spec: np.ndarray  # [F, bins] complex
    power: np.ndarray  # [F, bins] float64
    n_samples: int
    n_fft: int
    hop: int


def _stft(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> _Stft:
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("audio must be a non-empty 1-D array")
    n_fft, hop = N_FFT, HOP
    window = np.hanning(n_fft + 1)[:-1]
    pad = n_fft // 2
    padded = np.pad(arr, (pad, pad))
    n_frames = (padded.size - n_fft) // hop + 1
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = padded[idx] * window
    spec = np.fft.rfft(frames, axis=1)
    power = spec.real * spec.real + spec.imag * spec.imag
    return _Stft(spec=spec, power=power, n_samples=arr.size, n_fft=n_fft, hop=hop)


def _frames_band_energy(stft: _Stft) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    freqs, edges, band_idx, valid, mat = _band_setup(
        SAMPLE_RATE, stft.n_fft, N_BANDS, FMIN, FMAX
    )
    band_energy = stft.power @ mat.T  # [F, N_BANDS]
    return band_energy, band_idx, valid, freqs


def spectral_features(
    audio: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    n_bands: int = N_BANDS,
) -> np.ndarray:
    """Deterministic 24-dim synthetic voiceprint embedding."""
    stft = _stft(audio, sample_rate)
    _, _, _, _, mat = _band_setup(sample_rate, stft.n_fft, n_bands, FMIN, FMAX)
    band_energy = (stft.power @ mat.T).sum(axis=0)
    feat = _band_features(band_energy[None, :])[0]
    return feat.astype(np.float32)


@lru_cache(maxsize=4)
def _default_voice_templates(
    sample_rate: int, n_bands: int
) -> Tuple[Tuple[str, ...], np.ndarray]:
    names = tuple(sorted(VOICE_FREQUENCIES))
    feats = np.stack(
        [
            spectral_features(
                synth_voice(name, 300, sample_rate=sample_rate, fade_ms=0.0),
                sample_rate=sample_rate,
                n_bands=n_bands,
            )
            for name in names
        ]
    )
    return names, feats


def classify_voice(
    audio: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    voices: Optional[Mapping[str, Sequence[float]]] = None,
) -> Tuple[Optional[str], float]:
    """Return the closest synthetic voice name and cosine score."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim != 1 or arr.size == 0 or rms(arr) < 1e-6:
        return None, 0.0
    feat = spectral_features(arr, sample_rate=sample_rate)
    if voices is None:
        names, templates = _default_voice_templates(sample_rate, N_BANDS)
    else:
        names = tuple(sorted(voices))
        templates = np.stack(
            [
                spectral_features(
                    synth_voice(voices[n], 300, sample_rate=sample_rate, fade_ms=0.0),
                    sample_rate=sample_rate,
                )
                for n in names
            ]
        )
    sims = templates @ feat
    best = int(np.argmax(sims))
    return names[best], float(sims[best])


def _band_masks_to_bins(
    band_masks: np.ndarray,
    band_idx: np.ndarray,
    valid: np.ndarray,
    n_bins: int,
) -> np.ndarray:
    out = np.zeros((band_masks.shape[0], n_bins), dtype=np.float64)
    out[:, valid] = band_masks[:, band_idx[valid]]
    return out


def _reconstruct(
    stft: _Stft, bin_mask: np.ndarray
) -> np.ndarray:
    n_fft, hop = stft.n_fft, stft.hop
    window = np.hanning(n_fft + 1)[:-1]
    n_frames = stft.spec.shape[0]
    out_spec = stft.spec * bin_mask
    time_frames = np.fft.irfft(out_spec, n=n_fft, axis=1) * window
    padded_len = stft.n_samples + n_fft
    buf = np.zeros(padded_len, dtype=np.float64)
    norm = np.zeros(padded_len, dtype=np.float64)
    w2 = window * window
    for i in range(n_frames):
        s = i * hop
        buf[s : s + n_fft] += time_frames[i]
        norm[s : s + n_fft] += w2
    out = buf / np.maximum(norm, 1e-8)
    pad = n_fft // 2
    return out[pad : pad + stft.n_samples].astype(np.float32)


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------
class SpectralVoiceprintBackend:
    """Pure-NumPy voiceprint extractor matching the synthetic voices."""

    def __init__(self, sample_rate: int = SAMPLE_RATE) -> None:
        self.sample_rate = sample_rate

    def extract(self, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError("audio must be a non-empty 1-D array")
        if sample_rate != self.sample_rate:
            raise ValueError(f"expected sample_rate={self.sample_rate}")
        return spectral_features(arr, sample_rate=sample_rate)


class ScriptedDiarizationBackend:
    """Emit diarization probabilities from scripted ``(start_ms, end_ms, slot)``."""

    def __init__(
        self,
        script: Iterable[Tuple[float, float, int]],
        sample_rate: int = SAMPLE_RATE,
        frame_ms: int = 10,
        max_speakers: int = 8,
    ) -> None:
        if not (1 <= max_speakers <= 8):
            raise ValueError("max_speakers must be in [1, 8]")
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.frame_hop_samples = frame_ms * sample_rate // 1000
        self.max_speakers = max_speakers
        intervals: List[Tuple[int, int, int]] = []
        for start_ms, end_ms, slot in script:
            if end_ms <= start_ms:
                raise ValueError("script interval end_ms must exceed start_ms")
            if not (0 <= int(slot) < max_speakers):
                raise ValueError(f"slot {slot} out of range [0, {max_speakers})")
            intervals.append(
                (
                    int(round(start_ms * sample_rate / 1000.0)),
                    int(round(end_ms * sample_rate / 1000.0)),
                    int(slot),
                )
            )
        self._intervals = sorted(intervals)

    def process_chunk(
        self,
        audio: np.ndarray,
        start_sample: int,
        is_final: bool = False,
    ) -> List[DiarizationResult]:
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim != 1:
            raise ValueError("audio must be mono 1-D")
        hop = self.frame_hop_samples
        n_frames = arr.size // hop
        if n_frames <= 0:
            return []
        probs = np.full((n_frames, self.max_speakers), 0.01, dtype=np.float32)
        for i in range(n_frames):
            ts = int(start_sample) + i * hop
            for s0, s1, slot in self._intervals:
                if s0 <= ts < s1:
                    probs[i, slot] = 0.99
        return [
            DiarizationResult(
                start_sample=int(start_sample),
                frame_hop_samples=hop,
                probs=probs,
                is_final=is_final,
            )
        ]

    def flush(self) -> List[DiarizationResult]:
        return []

    def reset(self) -> None:
        return None


class SpectralTseBackend:
    """Spectral-mask target speaker extraction using a voiceprint cue."""

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        gate_slope: float = 12.0,
        gate_center: float = 0.25,
    ) -> None:
        self.sample_rate = sample_rate
        self.gate_slope = gate_slope
        self.gate_center = gate_center

    def capability(self) -> TseCapability:
        return TseCapability(
            max_targets=8,
            supports_batch=False,
            supports_quality_score=False,
        )

    def extract(
        self,
        audio: np.ndarray,
        target_cue: np.ndarray,
        sample_rate: int = SAMPLE_RATE,
    ) -> np.ndarray:
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError("audio must be a non-empty 1-D array")
        if not np.all(np.isfinite(arr)):
            raise ValueError("audio contains non-finite samples")
        if sample_rate != self.sample_rate:
            raise ValueError(f"expected sample_rate={self.sample_rate}")
        cue = np.asarray(target_cue, dtype=np.float32)
        if cue.ndim != 1 or cue.size != N_BANDS:
            raise ValueError(f"target_cue must be a 1-D vector of length {N_BANDS}")
        if not np.all(np.isfinite(cue)):
            raise ValueError("target_cue contains non-finite values")
        cue_norm = float(np.linalg.norm(cue))
        if cue_norm <= 1e-8:
            raise ValueError("target_cue has near-zero norm")
        cue_unit = cue / cue_norm
        profile = np.clip(cue_unit, 0.0, None)
        if float(profile.max()) <= 1e-8:
            raise ValueError("target_cue has no positive spectral bands")
        profile = profile / float(profile.max())

        stft = _stft(arr)
        band_energy, band_idx, valid, _ = _frames_band_energy(stft)
        feats = _band_features(band_energy)
        sim = feats @ cue_unit
        gate = 1.0 / (1.0 + np.exp(-self.gate_slope * (sim - self.gate_center)))
        band_masks = gate[:, None] * profile[None, :]
        bin_mask = _band_masks_to_bins(band_masks, band_idx, valid, stft.spec.shape[1])
        return _reconstruct(stft, bin_mask)


class SpectralBssBackend:
    """Template-based spectral separation of the synthetic voices."""

    def __init__(
        self,
        voices: Optional[Mapping[str, Sequence[float]]] = None,
        sample_rate: int = SAMPLE_RATE,
        temperature: float = 12.0,
        min_rms: float = 5e-3,
    ) -> None:
        self.sample_rate = sample_rate
        self.temperature = temperature
        self.min_rms = min_rms
        self.voices: Dict[str, Tuple[float, ...]] = {
            name: tuple(float(f) for f in freqs)
            for name, freqs in (voices or VOICE_FREQUENCIES).items()
        }
        names: List[str] = sorted(self.voices)
        templates: List[np.ndarray] = []
        profiles: List[np.ndarray] = []
        for name in names:
            feat = spectral_features(
                synth_voice(self.voices[name], 300, sample_rate=sample_rate, fade_ms=0.0),
                sample_rate=sample_rate,
            )
            templates.append(feat)
            prof = np.clip(feat, 0.0, None)
            prof = prof / max(float(prof.max()), 1e-8)
            profiles.append(prof)
        self._names = tuple(names)
        self._templates = np.stack(templates) if templates else np.zeros((0, N_BANDS))
        self._profiles = np.stack(profiles) if profiles else np.zeros((0, N_BANDS))

    def capability(self) -> BssCapability:
        return BssCapability(max_sources=max(1, len(self._names)))

    def separate(
        self,
        audio: np.ndarray,
        sample_rate: int = SAMPLE_RATE,
        max_sources: int = 2,
    ) -> List[BssSource]:
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError("audio must be a non-empty 1-D array")
        if not np.all(np.isfinite(arr)):
            raise ValueError("audio contains non-finite samples")
        if sample_rate != self.sample_rate:
            raise ValueError(f"expected sample_rate={self.sample_rate}")
        if max_sources < 1:
            raise ValueError("max_sources must be positive")
        if self._templates.shape[0] == 0:
            return []
        stft = _stft(arr)
        band_energy, band_idx, valid, _ = _frames_band_energy(stft)
        feats = _band_features(band_energy)
        sims = feats @ self._templates.T  # [F, K]
        logits = self.temperature * sims
        logits = logits - logits.max(axis=1, keepdims=True)
        weights = np.exp(logits)
        weights = weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
        max_w = weights.max(axis=1, keepdims=True)
        ratio = weights / np.maximum(max_w, 1e-12)

        candidates: List[Tuple[float, str, np.ndarray]] = []
        for j, name in enumerate(self._names):
            band_masks = ratio[:, j : j + 1] * self._profiles[j][None, :]
            bin_mask = _band_masks_to_bins(
                band_masks, band_idx, valid, stft.spec.shape[1]
            )
            src = _reconstruct(stft, bin_mask)
            level = rms(src)
            if level >= self.min_rms:
                candidates.append((level, name, src))
        candidates.sort(key=lambda item: (-item[0], item[1]))
        selected = candidates[:max_sources]
        if not selected:
            return []
        top = max(level for level, _, _ in selected)
        return [
            BssSource(
                audio=src,
                confidence=float(min(1.0, level / max(top, 1e-9))),
                source_id=f"bss-{idx}",
                quality=float(level),
            )
            for idx, (level, _, src) in enumerate(selected)
        ]


@dataclass(frozen=True)
class AsrScriptEntry:
    speaker: Optional[str]
    start_ms: float
    end_ms: float
    text: str
    language: str = "zh"
    emotion: str = "neutral"
    events: Tuple[str, ...] = ()


def _coerce_script_entry(entry: object) -> AsrScriptEntry:
    if isinstance(entry, AsrScriptEntry):
        return entry
    if isinstance(entry, Mapping):
        return AsrScriptEntry(
            speaker=entry.get("speaker"),
            start_ms=float(entry["start_ms"]),
            end_ms=float(entry["end_ms"]),
            text=str(entry.get("text", "")),
            language=str(entry.get("language", "zh")),
            emotion=str(entry.get("emotion", "neutral")),
            events=tuple(entry.get("events", ())),
        )
    if isinstance(entry, (tuple, list)):
        if len(entry) < 4:
            raise ValueError("tuple script entries need at least (speaker, start, end, text)")
        speaker = entry[0]
        return AsrScriptEntry(
            speaker=None if speaker in (None, "*", "") else str(speaker),
            start_ms=float(entry[1]),
            end_ms=float(entry[2]),
            text=str(entry[3]),
            language=str(entry[4]) if len(entry) > 4 else "zh",
            emotion=str(entry[5]) if len(entry) > 5 else "neutral",
            events=tuple(entry[6]) if len(entry) > 6 and entry[6] else (),
        )
    raise TypeError(f"unsupported ASR script entry: {type(entry)!r}")


class ScriptedAsrBackend:
    """Time- and voice-keyed scripted ASR for deterministic integration tests."""

    def __init__(
        self,
        script: Optional[Iterable[object]] = None,
        sample_rate: int = SAMPLE_RATE,
        voice_threshold: float = 0.85,
        default_text: str = "",
        voices: Optional[Mapping[str, Sequence[float]]] = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.voice_threshold = voice_threshold
        self.default_text = default_text
        self._voices = voices
        self._entries: List[AsrScriptEntry] = [
            _coerce_script_entry(e) for e in (script or [])
        ]
        self.calls: List[dict] = []

    def transcribe(
        self,
        audio: np.ndarray,
        start_sample: int,
        end_sample: int,
        sample_rate: int = SAMPLE_RATE,
    ) -> AsrResult:
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError("audio must be a non-empty 1-D array")
        if sample_rate != self.sample_rate:
            raise ValueError(f"expected sample_rate={self.sample_rate}")
        voice, score = classify_voice(arr, sample_rate=sample_rate, voices=self._voices)
        confident_voice = voice if (voice is not None and score >= self.voice_threshold) else None
        self.calls.append(
            {
                "audio": arr.copy(),
                "start_sample": int(start_sample),
                "end_sample": int(end_sample),
                "voice": voice,
                "voice_score": score,
                "confident_voice": confident_voice,
            }
        )
        sr = self.sample_rate
        best: Optional[Tuple[int, int, int, AsrScriptEntry]] = None
        for idx, entry in enumerate(self._entries):
            s0 = int(round(entry.start_ms * sr / 1000.0))
            s1 = int(round(entry.end_ms * sr / 1000.0))
            overlap = max(0, min(end_sample, s1) - max(start_sample, s0))
            if overlap <= 0:
                continue
            if confident_voice is not None and entry.speaker is not None:
                if entry.speaker != confident_voice:
                    continue
            # Speaker-matched entries outrank generic (speaker=None) fallbacks;
            # within the same priority, prefer the largest time overlap.
            if confident_voice is None:
                priority = 0
            else:
                priority = 0 if entry.speaker == confident_voice else 1
            key = (priority, -overlap, idx)
            if best is None or key < (best[0], best[1], best[2]):
                best = (key[0], key[1], key[2], entry)
        if best is None:
            return AsrResult(text=self.default_text)
        entry = best[3]
        return AsrResult(
            text=entry.text,
            language=entry.language,
            emotion=entry.emotion,
            events=tuple(entry.events),
        )


__all__ = [
    "AsrScriptEntry",
    "HOP",
    "N_BANDS",
    "N_FFT",
    "SAMPLE_RATE",
    "ScriptedAsrBackend",
    "ScriptedDiarizationBackend",
    "SpectralBssBackend",
    "SpectralTseBackend",
    "SpectralVoiceprintBackend",
    "VOICE_FREQUENCIES",
    "classify_voice",
    "mix_voices",
    "place_voice",
    "spectral_features",
    "synth_voice",
]
