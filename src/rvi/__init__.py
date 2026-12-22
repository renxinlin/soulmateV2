"""Robot single-microphone streaming voice input module."""

from .config import EngineConfig
from .core.engine import VoiceInputEngine
from .core.floor import FloorManager
from .core.metrics import Metrics
from .core.registry import VoiceprintRegistry
from .core.tracks import SpeakerTrack, TrackManager

__all__ = [
    "EngineConfig",
    "FloorManager",
    "Metrics",
    "SpeakerTrack",
    "TrackManager",
    "VoiceInputEngine",
    "VoiceprintRegistry",
]

__version__ = "0.1.0"
