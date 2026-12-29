"""Optional TTS configuration (belongs to business/TTS side, not core)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TtsConfig:
    """Configuration for the optional TTS integration package.

    This is intentionally separate from ``rvi.config.EngineConfig`` so the
    voice input core never depends on TTS/MeloTTS.
    """

    enabled: bool = False
    backend: str = "melotts"
    model_dir: str = ""
    device: str = "cpu"
    language: str = "ZH"
    voice_id: str = ""
    speed: float = 1.0
    volume: float = 1.0
    sample_rate: int = 16000
    chunk_ms: int = 20
    playback_queue_ms: int = 2000
    interrupt_on_new_speak: bool = True
    fade_out_ms: int = 10
    aec_ref_delay_ms: float = 0.0
    reference_ring_ms: int = 1000

    def __post_init__(self) -> None:
        if not isinstance(self.backend, str) or not self.backend.strip():
            raise ValueError("backend must be a non-empty string")
        if int(self.sample_rate) != self.sample_rate or self.sample_rate <= 0:
            raise ValueError("sample_rate must be a positive integer")
        if int(self.chunk_ms) != self.chunk_ms or self.chunk_ms <= 0:
            raise ValueError("chunk_ms must be a positive integer")
        if (
            int(self.playback_queue_ms) != self.playback_queue_ms
            or self.playback_queue_ms <= 0
        ):
            raise ValueError("playback_queue_ms must be a positive integer")
        if self.playback_queue_ms < self.chunk_ms:
            raise ValueError("playback_queue_ms must be >= chunk_ms")
        if not (self.speed > 0.0) or self.speed != self.speed:
            raise ValueError("speed must be a positive finite number")
        if not (0.0 <= self.volume <= 1.0):
            raise ValueError("volume must be in [0, 1]")
        if not (self.volume == self.volume):
            raise ValueError("volume must be finite")
        if int(self.fade_out_ms) != self.fade_out_ms or self.fade_out_ms < 0:
            raise ValueError("fade_out_ms must be a non-negative integer")
        if (
            self.aec_ref_delay_ms != self.aec_ref_delay_ms
            or self.aec_ref_delay_ms < 0.0
        ):
            raise ValueError("aec_ref_delay_ms must be a non-negative finite number")
        if (
            int(self.reference_ring_ms) != self.reference_ring_ms
            or self.reference_ring_ms <= 0
        ):
            raise ValueError("reference_ring_ms must be a positive integer")
        if not isinstance(self.model_dir, str) or not isinstance(self.device, str):
            raise ValueError("model_dir and device must be strings")
        if not isinstance(self.language, str) or not isinstance(self.voice_id, str):
            raise ValueError("language and voice_id must be strings")

    @property
    def chunk_samples(self) -> int:
        return max(
            1,
            int(round(self.sample_rate * self.chunk_ms / 1000.0)),
        )

    @property
    def ref_delay_samples(self) -> int:
        return max(
            0,
            int(round(self.aec_ref_delay_ms * self.sample_rate / 1000.0)),
        )


__all__ = ["TtsConfig"]
