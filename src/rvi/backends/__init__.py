"""Backend protocols and implementations."""

from .aec import LoopbackAec
from .aec_device import (
    AecDeviceConfig,
    AlignmentAecBackend,
    PassThroughAecBackend,
    RefDelayLine,
    RknnAecBackend,
    SpeexAecBackend,
    WebrtcAecBackend,
    create_aec_backend,
    detect_soc,
    estimate_alignment_offset,
)
from .base import (
    AecBackend,
    AsrBackend,
    BackendUnavailableError,
    BssBackend,
    DiarizationBackend,
    TranscriptCorrector,
    TseBackend,
    VadBackend,
    VoiceprintBackend,
)
from .funasr_vad import FsmnVadBackend
from .llm_corrector import (
    LlmCorrectionError,
    OpenAICompatibleCorrector,
    build_llm_corrector,
)
from .mossformer2_bss import MossFormer2BssBackend
from .mossformer2_runner import MossFormer2LocalRunner
from .nemotron_diarization import NemotronDiarizationBackend
from .sensevoice import SenseVoiceAsrBackend
from .sim import (
    AsrScriptEntry,
    ScriptedAsrBackend,
    ScriptedDiarizationBackend,
    SpectralBssBackend,
    SpectralTseBackend,
    SpectralVoiceprintBackend,
    classify_voice,
    mix_voices,
    place_voice,
    spectral_features,
    synth_voice,
)
from .vad import EnergyVadBackend
from .voiceprint_features import campplus_fbank_features
from .voiceprint_onnx import OnnxVoiceprintBackend
from .wesep_tse import WesepOnnxRunner, WesepOnlineBsrnnBackend

__all__ = [
    "AecBackend",
    "AecDeviceConfig",
    "AlignmentAecBackend",
    "AsrBackend",
    "AsrScriptEntry",
    "BackendUnavailableError",
    "BssBackend",
    "DiarizationBackend",
    "EnergyVadBackend",
    "FsmnVadBackend",
    "LlmCorrectionError",
    "LoopbackAec",
    "MossFormer2BssBackend",
    "MossFormer2LocalRunner",
    "NemotronDiarizationBackend",
    "OnnxVoiceprintBackend",
    "OpenAICompatibleCorrector",
    "PassThroughAecBackend",
    "RefDelayLine",
    "RknnAecBackend",
    "ScriptedAsrBackend",
    "ScriptedDiarizationBackend",
    "SenseVoiceAsrBackend",
    "SpeexAecBackend",
    "SpectralBssBackend",
    "SpectralTseBackend",
    "SpectralVoiceprintBackend",
    "TranscriptCorrector",
    "TseBackend",
    "VadBackend",
    "VoiceprintBackend",
    "WebrtcAecBackend",
    "WesepOnnxRunner",
    "WesepOnlineBsrnnBackend",
    "build_llm_corrector",
    "campplus_fbank_features",
    "classify_voice",
    "create_aec_backend",
    "detect_soc",
    "estimate_alignment_offset",
    "mix_voices",
    "place_voice",
    "spectral_features",
    "synth_voice",
]
