"""Convenience factory that wires the engine to project-local models.

Every backend built here resolves its weights from ``<project>/models`` (or
``RVI_MODELS_DIR``) via :mod:`rvi.models`.  Backends stay lazy: creating the
set does not load torch or ONNX sessions until the first call.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .backends import (
    LoopbackAec,
    MossFormer2BssBackend,
    TranscriptCorrector,
    WesepOnlineBsrnnBackend,
    build_llm_corrector,
)
from .backends.funasr_vad import FsmnVadBackend
from .backends.nemotron_diarization import NemotronDiarizationBackend
from .backends.sensevoice import SenseVoiceAsrBackend
from .backends.voiceprint_onnx import OnnxVoiceprintBackend
from .config import EngineConfig
from .core.engine import VoiceInputEngine
from .core.registry import VoiceprintRegistry


@dataclass
class LocalBackends:
    aec: LoopbackAec
    vad: FsmnVadBackend
    diarization: NemotronDiarizationBackend
    asr: SenseVoiceAsrBackend
    voiceprint: OnnxVoiceprintBackend
    tse: WesepOnlineBsrnnBackend
    bss: MossFormer2BssBackend


def build_local_backends(
    config: Optional[EngineConfig] = None,
    *,
    device: str = "cpu",
    device_map: str = "cpu",
) -> LocalBackends:
    """Build all model backends with defaults pointing at ``models/``."""
    cfg = config or EngineConfig()
    voiceprint = OnnxVoiceprintBackend()
    return LocalBackends(
        aec=LoopbackAec(),
        vad=FsmnVadBackend(
            device=device,
            sample_rate=cfg.sample_rate,
            rtf_avg_log_enabled=cfg.rtf_avg_log_enabled,
        ),
        diarization=NemotronDiarizationBackend(
            device_map=device_map,
            sample_rate=cfg.sample_rate,
            frame_ms=cfg.diar_frame_ms,
        ),
        asr=SenseVoiceAsrBackend(
            device=device,
            sample_rate=cfg.sample_rate,
            rtf_avg_log_enabled=cfg.rtf_avg_log_enabled,
        ),
        voiceprint=voiceprint,
        tse=WesepOnlineBsrnnBackend(
            sample_rate=cfg.sample_rate,
            voiceprint=voiceprint,
            min_cue_similarity=cfg.tse_min_cue_similarity,
        ),
        bss=MossFormer2BssBackend(sample_rate=cfg.sample_rate),
    )


def build_local_engine(
    config: Optional[EngineConfig] = None,
    *,
    backends: Optional[LocalBackends] = None,
    registry: Optional[VoiceprintRegistry] = None,
    corrector: Optional[TranscriptCorrector] = None,
    device: str = "cpu",
    device_map: str = "cpu",
) -> VoiceInputEngine:
    cfg = config or EngineConfig()
    chosen = backends or build_local_backends(
        cfg, device=device, device_map=device_map
    )
    if corrector is None:
        corrector = build_llm_corrector(cfg)
    if registry is None:
        registry = VoiceprintRegistry(
            backend=chosen.voiceprint,
            sample_rate=cfg.sample_rate,
            min_enroll_ms=cfg.voiceprint_min_enroll_ms,
            min_rms=cfg.voiceprint_min_rms,
            min_score=cfg.identity_min_score,
            min_margin=cfg.identity_min_margin,
        )
    return VoiceInputEngine(
        cfg,
        aec=chosen.aec,
        vad=chosen.vad,
        diarization=chosen.diarization,
        asr=chosen.asr,
        voiceprint=chosen.voiceprint,
        tse=chosen.tse,
        bss=chosen.bss,
        registry=registry,
        corrector=corrector,
    )


def register_speaker_reference(
    backends: LocalBackends,
    speaker_id: str,
    reference_audio: np.ndarray,
    embedding: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Bind reference audio to a speaker cue so local TSE can resolve it."""
    if embedding is None:
        embedding = backends.voiceprint.extract(reference_audio, 16000)
    return backends.tse.register_reference(
        reference_audio, speaker_id=speaker_id, embedding=embedding
    )


__all__ = [
    "LocalBackends",
    "build_local_backends",
    "build_local_engine",
    "register_speaker_reference",
]
