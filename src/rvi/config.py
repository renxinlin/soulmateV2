"""Configuration for the streaming voice input engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple
from urllib.parse import urlparse

DEFAULT_SAMPLE_RATE = 16000
_LLM_PROMPT_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
)


@dataclass(frozen=True)
class EngineConfig:
    """Runtime configuration.

    All timing values are expressed in milliseconds and converted to sample
    counts for the 16 kHz mono pipeline. Invalid or internally inconsistent
    configurations fail fast in ``__post_init__``.
    """

    # Audio / framing
    sample_rate: int = DEFAULT_SAMPLE_RATE
    frame_ms: int = 10
    process_ms: int = 20

    # Endpointing
    pre_roll_ms: int = 300
    post_roll_ms: int = 100
    end_silence_ms: int = 500
    min_speech_ms: int = 200
    max_utterance_ms: int = 12000

    # Diarization
    diar_chunk_ms: int = 320
    diar_frame_ms: int = 10
    diar_active_threshold: float = 0.5
    max_speakers: int = 8
    diar_history_s: int = 60

    # Overlap / routing
    overlap_ratio_threshold: float = 0.15
    min_overlap_ms: int = 160
    tse_enabled: bool = True
    bss_enabled: bool = True
    bss_async: bool = True
    bss_queue_size: int = 8
    bss_max_sources: int = 2

    # Overlap orchestration (known-speaker TSE -> residual BSS -> per-branch ASR)
    tse_max_targets: int = 8
    tse_target_timeout_ms: int = 30000
    overlap_join_timeout_ms: int = 30000
    overlap_max_speakers: int = 8
    speaker_min_active_ms: int = 100
    source_min_rms: float = 1e-4
    source_min_ms: int = 50
    tse_residual_min_score: float = 0.5
    residual_gain_mode: str = "unit"
    residual_cancel_gain_min: float = 0.0
    residual_cancel_gain_max: float = 1.0
    residual_min_rms: float = 1e-3
    residual_min_ms: int = 100
    asr_max_concurrency: int = 1
    asr_task_timeout_ms: int = 30000

    # Voiceprint evidence / identity
    voiceprint_evidence_ms: int = 600
    voiceprint_min_enroll_ms: int = 1500
    identity_min_score: float = 0.70
    identity_min_margin: float = 0.08
    tse_use_enrolled_cue: bool = True
    tse_min_cue_similarity: float = 0.50
    voiceprint_min_rms: float = 1e-4

    # Echo handling
    echo_tail_ms: int = 200

    # Buffers
    ring_seconds: int = 30

    # LLM transcript correction tail (server-side OpenAI-compatible endpoint)
    llm_correction_enabled: bool = False
    llm_base_url: str = ""
    llm_model: str = ""
    llm_api_key_env: str = "RVI_LLM_API_KEY"
    llm_timeout_ms: int = 1500
    llm_prompt: str = "general_zh"
    llm_temperature: float = 0.0
    llm_max_tokens: int = 256
    llm_context_turns: int = 2
    llm_glossary: Tuple[str, ...] = ()

    # Diagnostics / logging
    rtf_avg_log_enabled: bool = False

    def __post_init__(self) -> None:
        if self.sample_rate != DEFAULT_SAMPLE_RATE:
            raise ValueError("MVP pipeline is fixed at 16000 Hz mono input")
        if self.frame_ms <= 0 or self.process_ms <= 0:
            raise ValueError("frame_ms and process_ms must be positive")
        if self.process_ms % self.frame_ms != 0:
            raise ValueError("process_ms must be an integer multiple of frame_ms")
        if self.diar_frame_ms <= 0 or self.diar_frame_ms % self.frame_ms != 0:
            raise ValueError("diar_frame_ms must be a positive multiple of frame_ms")
        if self.diar_chunk_ms <= 0 or self.diar_chunk_ms % self.diar_frame_ms != 0:
            raise ValueError("diar_chunk_ms must be a positive multiple of diar_frame_ms")
        if self.pre_roll_ms < 0 or self.post_roll_ms < 0:
            raise ValueError("pre_roll_ms and post_roll_ms must be non-negative")
        if self.end_silence_ms <= 0 or self.min_speech_ms <= 0:
            raise ValueError("end_silence_ms and min_speech_ms must be positive")
        if self.end_silence_ms < self.diar_chunk_ms + self.process_ms:
            raise ValueError(
                "end_silence_ms must be >= diar_chunk_ms + process_ms so that "
                "diarization covers the utterance tail before endpoint confirmation"
            )
        if self.max_utterance_ms < self.min_speech_ms:
            raise ValueError("max_utterance_ms must be >= min_speech_ms")
        for name in (
            "diar_active_threshold",
            "overlap_ratio_threshold",
            "identity_min_score",
            "tse_min_cue_similarity",
        ):
            value = getattr(self, name)
            if not (0.0 < value <= 1.0):
                raise ValueError(f"{name} must be in (0, 1]")
        if not (0.0 <= self.identity_min_margin < 1.0):
            raise ValueError("identity_min_margin must be in [0, 1)")
        if not (1 <= self.max_speakers <= 8):
            raise ValueError("max_speakers must be in [1, 8]")
        if self.min_overlap_ms <= 0 or self.voiceprint_evidence_ms <= 0:
            raise ValueError("min_overlap_ms and voiceprint_evidence_ms must be positive")
        if self.voiceprint_evidence_ms % self.diar_frame_ms != 0:
            raise ValueError("voiceprint_evidence_ms must be a multiple of diar_frame_ms")
        if self.voiceprint_min_enroll_ms <= 0:
            raise ValueError("voiceprint_min_enroll_ms must be positive")
        if self.voiceprint_min_rms < 0:
            raise ValueError("voiceprint_min_rms must be non-negative")
        if self.echo_tail_ms < 0:
            raise ValueError("echo_tail_ms must be non-negative")
        if self.bss_queue_size < 1 or self.bss_max_sources < 1:
            raise ValueError("bss_queue_size and bss_max_sources must be positive")
        if self.tse_max_targets < 1:
            raise ValueError("tse_max_targets must be positive")
        if (
            self.tse_target_timeout_ms <= 0
            or self.overlap_join_timeout_ms <= 0
            or self.asr_task_timeout_ms <= 0
        ):
            raise ValueError(
                "tse_target_timeout_ms, overlap_join_timeout_ms and "
                "asr_task_timeout_ms must be positive"
            )
        if not (1 <= self.overlap_max_speakers <= self.max_speakers):
            raise ValueError(
                "overlap_max_speakers must be in [1, max_speakers]"
            )
        if self.speaker_min_active_ms <= 0:
            raise ValueError("speaker_min_active_ms must be positive")
        if self.source_min_rms <= 0 or self.source_min_ms <= 0:
            raise ValueError("source_min_rms and source_min_ms must be positive")
        if not (0.0 <= self.tse_residual_min_score <= 1.0):
            raise ValueError("tse_residual_min_score must be in [0, 1]")
        if self.residual_gain_mode not in ("unit", "ls"):
            raise ValueError("residual_gain_mode must be 'unit' or 'ls'")
        if not (
            0.0
            <= self.residual_cancel_gain_min
            <= self.residual_cancel_gain_max
            <= 1.0
        ):
            raise ValueError(
                "residual_cancel_gain_min/max must satisfy "
                "0 <= min <= max <= 1"
            )
        if self.residual_min_rms <= 0 or self.residual_min_ms <= 0:
            raise ValueError("residual_min_rms and residual_min_ms must be positive")
        if self.asr_max_concurrency < 1:
            raise ValueError("asr_max_concurrency must be positive")
        required_ring_ms = (
            self.max_utterance_ms
            + self.end_silence_ms
            + self.pre_roll_ms
            + 2 * self.diar_chunk_ms
        )
        if self.ring_seconds * 1000 < required_ring_ms:
            raise ValueError(
                f"ring_seconds must cover at least {required_ring_ms} ms of audio"
            )
        if self.diar_history_s * 1000 < self.ring_seconds * 1000 + self.max_utterance_ms:
            raise ValueError(
                "diar_history_s must cover ring_seconds plus max_utterance_ms"
            )

        if self.llm_timeout_ms <= 0:
            raise ValueError("llm_timeout_ms must be positive")
        if self.llm_temperature < 0:
            raise ValueError("llm_temperature must be non-negative")
        if self.llm_max_tokens <= 0:
            raise ValueError("llm_max_tokens must be positive")
        if self.llm_context_turns < 0:
            raise ValueError("llm_context_turns must be non-negative")
        llm_prompt = (self.llm_prompt or "").strip()
        if not llm_prompt or any(ch not in _LLM_PROMPT_CHARS for ch in llm_prompt):
            raise ValueError("llm_prompt must be a non-empty profile name")
        llm_base_url = (self.llm_base_url or "").strip()
        llm_model = (self.llm_model or "").strip()
        llm_api_key_env = (self.llm_api_key_env or "").strip()
        llm_glossary = tuple(
            dict.fromkeys(
                str(term).strip()
                for term in self.llm_glossary
                if str(term).strip()
            )
        )
        object.__setattr__(self, "llm_prompt", llm_prompt)
        object.__setattr__(self, "llm_base_url", llm_base_url)
        object.__setattr__(self, "llm_model", llm_model)
        object.__setattr__(self, "llm_api_key_env", llm_api_key_env)
        object.__setattr__(self, "llm_glossary", llm_glossary)
        if self.llm_correction_enabled:
            if not llm_base_url or not llm_model:
                raise ValueError(
                    "llm_base_url and llm_model are required when "
                    "llm_correction_enabled=True"
                )
            if any(ch.isspace() for ch in llm_base_url):
                raise ValueError("llm_base_url must not contain whitespace")
            parsed_url = urlparse(llm_base_url)
            if parsed_url.scheme not in ("http", "https") or not parsed_url.netloc:
                raise ValueError("llm_base_url must be an http(s) URL with a host")
            if parsed_url.username is not None or parsed_url.password is not None:
                raise ValueError(
                    "llm_base_url must not embed credentials; use llm_api_key_env"
                )

    # ---- Derived sample counts -------------------------------------------
    def _samples(self, ms: int) -> int:
        return ms * self.sample_rate // 1000

    @property
    def frame_samples(self) -> int:
        return self._samples(self.frame_ms)

    @property
    def process_samples(self) -> int:
        return self._samples(self.process_ms)

    @property
    def pre_roll_samples(self) -> int:
        return self._samples(self.pre_roll_ms)

    @property
    def post_roll_samples(self) -> int:
        return self._samples(self.post_roll_ms)

    @property
    def end_silence_samples(self) -> int:
        return self._samples(self.end_silence_ms)

    @property
    def min_speech_samples(self) -> int:
        return self._samples(self.min_speech_ms)

    @property
    def max_utterance_samples(self) -> int:
        return self._samples(self.max_utterance_ms)

    @property
    def diar_chunk_samples(self) -> int:
        return self._samples(self.diar_chunk_ms)

    @property
    def diar_frame_samples(self) -> int:
        return self._samples(self.diar_frame_ms)

    @property
    def evidence_samples(self) -> int:
        return self._samples(self.voiceprint_evidence_ms)

    @property
    def min_enroll_samples(self) -> int:
        return self._samples(self.voiceprint_min_enroll_ms)

    @property
    def overlap_min_samples(self) -> int:
        return self._samples(self.min_overlap_ms)

    @property
    def echo_tail_samples(self) -> int:
        return self._samples(self.echo_tail_ms)

    @property
    def ring_samples(self) -> int:
        return int(self.ring_seconds) * self.sample_rate
