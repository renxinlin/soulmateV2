"""Unit tests for configuration validation and the audio ring buffer."""

from __future__ import annotations

import numpy as np
import pytest

from rvi.audio import AudioRingBuffer, rms
from rvi.config import EngineConfig


def test_default_config_derived_values() -> None:
    cfg = EngineConfig()
    assert cfg.sample_rate == 16000
    assert cfg.frame_samples == 160
    assert cfg.process_samples == 320
    assert cfg.pre_roll_samples == 4800
    assert cfg.post_roll_samples == 1600
    assert cfg.end_silence_samples == 8000
    assert cfg.min_speech_samples == 3200
    assert cfg.max_utterance_samples == 192000
    assert cfg.diar_chunk_samples == 5120
    assert cfg.diar_frame_samples == 160
    assert cfg.evidence_samples == 9600
    assert cfg.min_enroll_samples == 24000
    assert cfg.overlap_min_samples == 2560
    assert cfg.echo_tail_samples == 3200
    assert cfg.ring_samples == 480000
    assert cfg.tse_min_cue_similarity == 0.5
    assert cfg.rtf_avg_log_enabled is False
    # New overlap/TSE/residual/BSS/ASR orchestration defaults.
    assert cfg.tse_max_targets == 8
    assert cfg.tse_target_timeout_ms == 30000
    assert cfg.overlap_join_timeout_ms == 30000
    assert cfg.overlap_max_speakers == 8
    assert cfg.speaker_min_active_ms == 100
    assert cfg.source_min_rms == 1e-4
    assert cfg.source_min_ms == 50
    assert cfg.tse_residual_min_score == 0.5
    assert cfg.residual_gain_mode == "unit"
    assert cfg.residual_cancel_gain_min == 0.0
    assert cfg.residual_cancel_gain_max == 1.0
    assert cfg.residual_min_rms == 1e-3
    assert cfg.residual_min_ms == 100
    assert cfg.asr_max_concurrency == 1
    assert cfg.asr_task_timeout_ms == 30000
    assert not hasattr(cfg, "wake_words")
    assert not hasattr(cfg, "backchannels")
    assert not hasattr(cfg, "active_dialog_window_ms")
    assert not hasattr(cfg, "require_wake_word_for_new_speaker")


def test_config_valid_custom_override() -> None:
    cfg = EngineConfig(
        max_utterance_ms=1000,
        tse_max_targets=3,
        overlap_max_speakers=4,
        residual_gain_mode="ls",
        residual_cancel_gain_min=0.1,
        residual_cancel_gain_max=0.9,
        asr_max_concurrency=2,
        llm_glossary=(" 小伴 ", "你好", "小伴"),
    )
    assert cfg.max_utterance_ms == 1000
    assert cfg.tse_max_targets == 3
    assert cfg.overlap_max_speakers == 4
    assert cfg.residual_gain_mode == "ls"
    assert cfg.residual_cancel_gain_min == 0.1
    assert cfg.residual_cancel_gain_max == 0.9
    assert cfg.asr_max_concurrency == 2
    assert cfg.llm_glossary == ("小伴", "你好")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sample_rate": 8000},
        {"frame_ms": 0},
        {"process_ms": 0},
        {"process_ms": 25},
        {"diar_frame_ms": 15},
        {"diar_chunk_ms": 155},
        {"pre_roll_ms": -1},
        {"post_roll_ms": -10},
        {"end_silence_ms": 0},
        {"end_silence_ms": 300},
        {"min_speech_ms": 0},
        {"max_utterance_ms": 100},
        {"diar_active_threshold": 0.0},
        {"diar_active_threshold": 1.1},
        {"overlap_ratio_threshold": 0.0},
        {"overlap_ratio_threshold": 1.2},
        {"identity_min_score": 0.0},
        {"identity_min_score": 1.5},
        {"identity_min_margin": -0.01},
        {"identity_min_margin": 1.0},
        {"tse_min_cue_similarity": 0.0},
        {"tse_min_cue_similarity": 1.1},
        {"max_speakers": 0},
        {"max_speakers": 9},
        {"min_overlap_ms": 0},
        {"voiceprint_evidence_ms": 0},
        {"voiceprint_evidence_ms": 605},
        {"voiceprint_min_enroll_ms": 0},
        {"voiceprint_min_rms": -0.1},
        {"echo_tail_ms": -1},
        {"bss_queue_size": 0},
        {"bss_max_sources": 0},
        {"ring_seconds": 5},
        {"diar_history_s": 40},
        {"tse_max_targets": 0},
        {"tse_target_timeout_ms": 0},
        {"overlap_join_timeout_ms": 0},
        {"overlap_max_speakers": 0},
        {"overlap_max_speakers": 9},
        {"speaker_min_active_ms": 0},
        {"source_min_rms": 0.0},
        {"source_min_ms": 0},
        {"tse_residual_min_score": -0.1},
        {"tse_residual_min_score": 1.1},
        {"residual_gain_mode": "bogus"},
        {"residual_cancel_gain_min": -0.1},
        {"residual_cancel_gain_max": 1.1},
        {"residual_cancel_gain_min": 0.8, "residual_cancel_gain_max": 0.2},
        {"residual_min_rms": 0.0},
        {"residual_min_ms": 0},
        {"asr_max_concurrency": 0},
        {"asr_task_timeout_ms": 0},
    ],
)
def test_config_rejects_invalid(kwargs) -> None:
    with pytest.raises(ValueError):
        EngineConfig(**kwargs)


def test_ring_buffer_contiguous_read_and_latest() -> None:
    ring = AudioRingBuffer(100)
    ring.append(np.array([1, 2, 3], dtype=np.float32), 0)
    ring.append(np.array([4, 5, 6, 7], dtype=np.float32), 3)
    assert ring.total_samples == 7
    assert ring.earliest_sample == 0
    assert ring.latest_sample == 7
    np.testing.assert_array_equal(ring.get(1, 6), np.array([2, 3, 4, 5, 6], dtype=np.float32))
    np.testing.assert_array_equal(ring.latest(3), np.array([5, 6, 7], dtype=np.float32))
    np.testing.assert_array_equal(ring.latest(50), np.array([1, 2, 3, 4, 5, 6, 7], dtype=np.float32))
    out = ring.get(0, 7)
    out[0] = 99
    assert ring.get(0, 1)[0] == 1


def test_ring_buffer_validation_and_trim() -> None:
    ring = AudioRingBuffer(5)
    ring.append(np.array([10, 11, 12], dtype=np.float32), 0)
    with pytest.raises(ValueError):
        ring.append(np.array([1], dtype=np.float32), 4)
    ring.append(np.array([13, 14, 15, 16], dtype=np.float32), 3)
    assert ring.total_samples == 5
    assert ring.earliest_sample == 2
    assert ring.latest_sample == 7
    np.testing.assert_array_equal(ring.get(2, 7), np.array([12, 13, 14, 15, 16], dtype=np.float32))
    with pytest.raises(IndexError):
        ring.get(1, 3)
    with pytest.raises(IndexError):
        ring.get(6, 8)
    with pytest.raises(ValueError):
        ring.get(3, 3)
    with pytest.raises(ValueError):
        ring.latest(0)

    ring.reset()
    assert ring.total_samples == 0
    ring.append(np.array([1, 2], dtype=np.float32), 100)
    assert ring.earliest_sample == 100
    assert ring.latest_sample == 102

    with pytest.raises(ValueError):
        AudioRingBuffer(0)
    with pytest.raises(ValueError):
        AudioRingBuffer(10).append(np.zeros((2, 2)))
    empty = AudioRingBuffer(10)
    empty.append(np.zeros(0, dtype=np.float32), 0)
    assert empty.total_samples == 0
    with pytest.raises(IndexError):
        empty.latest(1)


def test_rms() -> None:
    assert rms(np.zeros(0)) == 0.0
    assert rms(np.array([1.0, -1.0])) == pytest.approx(1.0)
    assert rms(np.array([3.0, 4.0])) == pytest.approx(np.sqrt(12.5))
