"""Shared helpers for the test-suite (deterministic, GPU-less simulation)."""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

from rvi import EngineConfig, VoiceInputEngine, VoiceprintRegistry
from rvi.backends.aec import LoopbackAec
from rvi.backends.sim import (
    ScriptedAsrBackend,
    ScriptedDiarizationBackend,
    SpectralVoiceprintBackend,
    synth_voice,
)
from rvi.backends.vad import EnergyVadBackend

SR = 16000


def ms(value: float) -> int:
    return int(round(value * SR / 1000.0))


def process_audio(
    engine: VoiceInputEngine,
    mic: np.ndarray,
    *,
    ref: Optional[np.ndarray] = None,
    tts=None,
    chunk_samples: int = 320,
    start_sample: int = 0,
    end_sample: Optional[int] = None,
) -> List[object]:
    """Feed ``mic`` in chunks through the engine and collect events."""
    events: List[object] = []
    end = mic.size if end_sample is None else min(int(end_sample), mic.size)
    pos = int(start_sample)
    while pos < end:
        stop = min(pos + chunk_samples, end)
        if tts is None:
            tts_value = None
        elif callable(tts):
            tts_value = bool(tts(pos))
        else:
            tts_value = bool(tts)
        ref_chunk = None if ref is None else ref[pos:stop]
        events.extend(engine.process_chunk(mic[pos:stop], ref_chunk, tts_value))
        pos = stop
    return events


def finish(engine: VoiceInputEngine, events: List[object], timeout: float = 5.0) -> List[object]:
    """Drain asynchronous BSS results and close the engine."""
    events.extend(engine.wait_async(timeout))
    events.extend(engine.close())
    return events


def of_type(events: Iterable[object], event_type: str) -> List[object]:
    return [e for e in events if getattr(e, "type", None) == event_type]


def make_engine(
    *,
    config: Optional[EngineConfig] = None,
    diar_script: Sequence[Tuple[float, float, int]] = (),
    asr_script: Sequence[object] = (),
    enroll: Sequence[Tuple[str, str]] = (),
    tse=None,
    bss=None,
    voiceprint: bool = True,
    asr=None,
    diarization=None,
    floor=None,
    corrector=None,
) -> Tuple[VoiceInputEngine, ScriptedAsrBackend, ScriptedDiarizationBackend]:
    cfg = config or EngineConfig()
    vp = SpectralVoiceprintBackend() if voiceprint else None
    registry = None
    if vp is not None:
        registry = VoiceprintRegistry(
            backend=vp,
            sample_rate=cfg.sample_rate,
            min_enroll_ms=cfg.voiceprint_min_enroll_ms,
            min_rms=cfg.voiceprint_min_rms,
            min_score=cfg.identity_min_score,
            min_margin=cfg.identity_min_margin,
        )
        for speaker_id, voice in enroll:
            duration = max(2000, cfg.voiceprint_min_enroll_ms + 200)
            registry.enroll(speaker_id, synth_voice(voice, duration, SR))
    if asr is None:
        asr_backend: object = ScriptedAsrBackend(asr_script)
    else:
        asr_backend = asr
    if diarization is None:
        diar_backend: object = ScriptedDiarizationBackend(diar_script)
    else:
        diar_backend = diarization
    engine = VoiceInputEngine(
        cfg,
        aec=LoopbackAec(),
        vad=EnergyVadBackend(),
        diarization=diar_backend,
        asr=asr_backend,
        voiceprint=vp,
        tse=tse,
        bss=bss,
        registry=registry,
        floor=floor,
        corrector=corrector,
    )
    return engine, asr_backend, diar_backend
