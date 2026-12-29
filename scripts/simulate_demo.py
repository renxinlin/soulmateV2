#!/usr/bin/env python3
"""Deterministic end-to-end simulation demo (no ML models required).

Runs a set of scripted scenarios through the real ``VoiceInputEngine`` using
the GPU-less simulation backends and writes every emitted event to
``artifacts/demo_events.jsonl`` plus a summary to ``artifacts/demo_summary.json``.

The demo validates orchestration, routing, degradation and event contracts.
It does NOT measure real model accuracy or latency.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rvi import EngineConfig, VoiceInputEngine, VoiceprintRegistry  # noqa: E402
from rvi.backends.aec import LoopbackAec  # noqa: E402
from rvi.backends.sim import (  # noqa: E402
    ScriptedAsrBackend,
    ScriptedDiarizationBackend,
    SpectralBssBackend,
    SpectralTseBackend,
    SpectralVoiceprintBackend,
    place_voice,
    synth_voice,
)
from rvi.backends.vad import EnergyVadBackend  # noqa: E402
from rvi.types import event_to_dict  # noqa: E402

SR = 16000
ARTIFACTS = ROOT / "artifacts"


def ms(value: float) -> int:
    return int(round(value * SR / 1000.0))


class FailingTse:
    """TSE backend that always fails, to exercise deterministic fallback."""

    def __init__(self) -> None:
        self.calls = 0

    def extract(self, audio, target_cue, sample_rate=SR):
        self.calls += 1
        raise RuntimeError("simulated TSE failure")


def make_engine(
    *,
    config: Optional[EngineConfig] = None,
    diar_script: Sequence[Tuple[float, float, int]] = (),
    asr_script: Sequence[object] = (),
    enroll: Sequence[Tuple[str, str]] = (),
    tse=None,
    bss=None,
) -> Tuple[VoiceInputEngine, ScriptedAsrBackend]:
    cfg = config or EngineConfig()
    vp = SpectralVoiceprintBackend()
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
    asr = ScriptedAsrBackend(asr_script)
    engine = VoiceInputEngine(
        cfg,
        aec=LoopbackAec(),
        vad=EnergyVadBackend(),
        diarization=ScriptedDiarizationBackend(diar_script),
        asr=asr,
        voiceprint=vp,
        tse=tse,
        bss=bss,
        registry=registry,
    )
    return engine, asr


def feed(
    engine: VoiceInputEngine,
    mic: np.ndarray,
    *,
    ref: Optional[np.ndarray] = None,
    tts: Optional[Callable[[int], bool]] = None,
    chunk_samples: int = 320,
) -> List[object]:
    events: List[object] = []
    pos = 0
    while pos < mic.size:
        stop = min(pos + chunk_samples, mic.size)
        tts_value = bool(tts(pos)) if callable(tts) else None
        ref_chunk = None if ref is None else ref[pos:stop]
        events.extend(engine.process_chunk(mic[pos:stop], ref_chunk, tts_value))
        pos = stop
    events.extend(engine.wait_async(timeout=5.0))
    events.extend(engine.close())
    return events


def of_type(events: Sequence[object], event_type: str) -> List[object]:
    return [e for e in events if getattr(e, "type", None) == event_type]


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------
def scenario_single_speaker_turns() -> Tuple[List[object], dict, str]:
    mic = np.zeros(ms(8500), dtype=np.float32)
    place_voice(mic, "alice", 300, 1800)
    place_voice(mic, "alice", 3000, 4000)
    place_voice(mic, "bob", 5200, 6200)
    place_voice(mic, "alice", 7200, 7700)
    engine, _ = make_engine(
        diar_script=[
            (300, 1900, 0),
            (3000, 4100, 0),
            (5200, 6300, 1),
            (7200, 7800, 0),
        ],
        asr_script=[
            ("alice", 0, 2500, "小伴，今天天气怎么样", "zh", "neutral", ()),
            ("alice", 2900, 4600, "那明天呢", "zh", "neutral", ()),
            ("bob", 5000, 6800, "我也想问", "zh", "neutral", ()),
            ("alice", 7000, 8000, "嗯", "zh", "neutral", ()),
        ],
        enroll=[("alice", "alice")],
    )
    events = feed(engine, mic)
    finals = of_type(events, "turn.final")
    assert len(finals) == 4
    assert [f.revision for f in finals] == [1, 1, 1, 1]
    assert all(f.route_reason == "single_speaker" for f in finals)
    assert all(f.segments[0].source == "raw" for f in finals)
    assert of_type(events, "turn.revision") == []
    assert finals[0].speaker_id == "alice"
    assert finals[2].speaker_id != "alice"
    engine.metrics.set("finalized_turns", len(finals))
    return (
        events,
        engine.metrics.snapshot(),
        "注册说话人 alice 与未注册 bob 的四轮语音输入：每轮不可变 turn.final（无 Floor 判定）",
    )


def scenario_overlap_tse_registry() -> Tuple[List[object], dict, str]:
    mic = np.zeros(ms(3000), dtype=np.float32)
    place_voice(mic, "alice", 200, 1800)
    place_voice(mic, "bob", 800, 1600)
    engine, _ = make_engine(
        diar_script=[
            (200, 800, 0),
            (800, 1600, 0),
            (800, 1600, 1),
            (1600, 1900, 0),
        ],
        asr_script=[
            ("alice", 0, 2400, "小伴，帮我查一下天气", "zh", "neutral", ()),
            ("bob", 700, 1700, "我也想知道", "zh", "neutral", ()),
        ],
        enroll=[("alice", "alice")],
        tse=SpectralTseBackend(),
        bss=SpectralBssBackend(),
    )
    events = feed(engine, mic)
    finals = of_type(events, "turn.final")
    assert len(finals) == 1
    final = finals[0]
    assert final.source == "mixed" and final.route_reason == "overlap_tse_residual_bss"
    assert final.speaker_id == "alice" and final.overlap is True
    assert final.degraded is False and final.revision == 1
    assert [(s.speaker_id, s.source) for s in final.segments] == [
        ("alice", "tse"),
        ("unknown_bss_1", "bss"),
    ]
    assert of_type(events, "turn.revision") == []
    engine.metrics.set("finalized_turns", len(finals))
    return (
        events,
        engine.metrics.snapshot(),
        "已知注册目标重叠：声纹 cue → 逐个 TSE 提取 alice → 残差 BSS 分离未知说话人 → 分路 ASR",
    )


def scenario_unknown_overlap_residual_bss() -> Tuple[List[object], dict, str]:
    mic = np.zeros(ms(2500), dtype=np.float32)
    place_voice(mic, "carol", 200, 1800)
    place_voice(mic, "dave", 300, 1700)
    engine, _ = make_engine(
        diar_script=[(200, 1800, 0), (300, 1700, 1)],
        asr_script=[
            ("carol", 0, 2000, "我是卡罗尔", "zh", "neutral", ()),
            ("dave", 0, 2000, "我是戴夫", "zh", "neutral", ()),
        ],
        tse=SpectralTseBackend(),
        bss=SpectralBssBackend(),
    )
    events = feed(engine, mic)
    finals = of_type(events, "turn.final")
    revisions = of_type(events, "turn.revision")
    assert len(finals) == 1 and revisions == []
    final = finals[0]
    assert final.source == "mixed" and final.route_reason == "overlap_residual_bss"
    assert final.degraded is False and final.overlap is True
    assert final.revision == 1
    assert {s.text for s in final.segments} == {"我是卡罗尔", "我是戴夫"}
    assert all(s.source == "bss" for s in final.segments)
    engine.metrics.set("finalized_turns", len(finals))
    return (
        events,
        engine.metrics.snapshot(),
        "未知重叠无 cue：未知说话人不进 TSE，残差（=clean）BSS 分离两路后一次收敛输出 turn.final",
    )


def scenario_tse_failure_fallback_bss() -> Tuple[List[object], dict, str]:
    mic = np.zeros(ms(3200), dtype=np.float32)
    place_voice(mic, "alice", 200, 1900)
    place_voice(mic, "bob", 900, 1700)
    failing_tse = FailingTse()
    engine, _ = make_engine(
        diar_script=[
            (200, 900, 0),
            (900, 1700, 0),
            (900, 1700, 1),
            (1700, 2000, 0),
        ],
        asr_script=[
            ("alice", 0, 2400, "小伴你好", "zh", "neutral", ()),
            ("bob", 800, 1800, "我也在", "zh", "neutral", ()),
        ],
        enroll=[("alice", "alice")],
        tse=failing_tse,
        bss=SpectralBssBackend(),
    )
    events = feed(engine, mic)
    finals = of_type(events, "turn.final")
    revisions = of_type(events, "turn.revision")
    assert failing_tse.calls == 1
    assert len(finals) == 1 and revisions == []
    final = finals[0]
    assert final.source == "mixed" and final.route_reason == "overlap_residual_bss"
    assert final.degraded is True and final.missing_branches == ("tse",)
    assert final.revision == 1
    assert final.segments[0].speaker_id == "alice"
    assert final.segments[0].source == "bss" and final.segments[0].fallback is True
    engine.metrics.set("finalized_turns", len(finals))
    return (
        events,
        engine.metrics.snapshot(),
        "TSE 抛异常：失败目标不参与残差消除，残差 BSS 恢复已知 alice 并输出 degraded turn.final",
    )


def scenario_tts_echo_only() -> Tuple[List[object], dict, str]:
    n = ms(3000)
    ref = np.zeros(n, dtype=np.float32)
    place_voice(ref, "robot", 0, 3000, amplitude=0.25)
    mic = (0.8 * ref).astype(np.float32)
    engine, _ = make_engine(
        diar_script=[(0, 3000, 0)],
        asr_script=[("alice", 0, 3000, "不该出现", "zh", "neutral", ())],
    )
    events = feed(engine, mic, ref=ref, tts=lambda _pos: True)
    assert events == []
    metrics = engine.metrics.snapshot()
    assert metrics["utterances_finalized"] == 0
    engine.metrics.set("finalized_turns", 0)
    return (
        events,
        engine.metrics.snapshot(),
        "TTS 回环参考 + 纯回声：AEC 消除后无语音事件、无转写",
    )


def scenario_tts_near_end_barge_in() -> Tuple[List[object], dict, str]:
    n = ms(3000)
    ref = np.zeros(n, dtype=np.float32)
    place_voice(ref, "robot", 0, 3000, amplitude=0.25)
    near = np.zeros(n, dtype=np.float32)
    place_voice(near, "alice", 800, 2400, amplitude=0.25)
    mic = (0.4 * ref + near).astype(np.float32)
    engine, _ = make_engine(
        diar_script=[(0, 3000, 0)],
        asr_script=[("alice", 0, 3000, "小伴你好", "zh", "happy", ())],
    )
    events = feed(engine, mic, ref=ref, tts=lambda _pos: True)
    started = of_type(events, "speech.started")
    candidates = of_type(events, "barge_in.candidate")
    finals = of_type(events, "turn.final")
    assert len(started) == 1 and started[0].tts_active is True
    assert len(candidates) == 1 and candidates[0].at_sample == ms(800)
    assert len(finals) == 1
    final = finals[0]
    assert final.text == "小伴你好"
    assert final.route_reason == "single_speaker" and final.revision == 1
    assert of_type(events, "turn.revision") == []
    engine.metrics.set("finalized_turns", len(finals))
    return (
        events,
        engine.metrics.snapshot(),
        "TTS 播放中近端语音：barge_in.candidate（advisory）→ 正常端点/ASR；是否打断由业务决定",
    )


def scenario_no_reference_half_duplex_tail() -> Tuple[List[object], dict, str]:
    mic = np.zeros(ms(3600), dtype=np.float32)
    place_voice(mic, "alice", 500, 1500)
    place_voice(mic, "alice", 2100, 3000)
    engine, _ = make_engine(
        diar_script=[(500, 1600, 0), (2100, 3100, 0)],
        asr_script=[
            ("alice", 0, 2000, "回声期", "zh", "neutral", ()),
            ("alice", 2000, 3200, "小伴我在", "zh", "neutral", ()),
        ],
    )
    stop_sample = ms(2000)
    events = feed(engine, mic, tts=lambda pos: pos < stop_sample)
    started = of_type(events, "speech.started")
    finals = of_type(events, "turn.final")
    assert len(started) == 1 and started[0].tts_active is False
    assert of_type(events, "barge_in.candidate") == []
    assert len(finals) == 1 and finals[0].text == "小伴我在"
    assert finals[0].speech_start_sample == ms(2200)
    metrics = engine.metrics.snapshot()
    assert metrics["echo_suppressed_frames"] == 110
    assert metrics["barge_in_candidates"] == 0
    engine.metrics.set("finalized_turns", len(finals))
    return (
        events,
        engine.metrics.snapshot(),
        "无参考半双工：TTS 期全帧抑制 + 停止后 200 ms 回声尾部门控（抑制 110 帧）",
    )


def scenario_short_noise_discarded() -> Tuple[List[object], dict, str]:
    mic = np.zeros(ms(1200), dtype=np.float32)
    place_voice(mic, "alice", 200, 300)
    engine, _ = make_engine(diar_script=[], asr_script=[])
    events = feed(engine, mic)
    discarded = of_type(events, "utterance.discarded")
    assert len(discarded) == 1 and discarded[0].reason == "too_short"
    assert of_type(events, "turn.final") == []
    engine.metrics.set("finalized_turns", 0)
    return (
        events,
        engine.metrics.snapshot(),
        "短于 min_speech_ms(200 ms) 的语音：utterance.discarded(reason=too_short)",
    )


SCENARIOS: Sequence[Tuple[str, Callable[[], Tuple[List[object], dict, str]]]] = (
    ("single_speaker_turns", scenario_single_speaker_turns),
    ("overlap_tse_registry", scenario_overlap_tse_registry),
    ("unknown_overlap_residual_bss", scenario_unknown_overlap_residual_bss),
    ("tse_failure_fallback_bss", scenario_tse_failure_fallback_bss),
    ("tts_echo_only", scenario_tts_echo_only),
    ("tts_near_end_barge_in", scenario_tts_near_end_barge_in),
    ("no_reference_half_duplex_tail", scenario_no_reference_half_duplex_tail),
    ("short_noise_discarded", scenario_short_noise_discarded),
)


def main() -> int:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    events_path = ARTIFACTS / "demo_events.jsonl"
    summary_path = ARTIFACTS / "demo_summary.json"

    records: List[dict] = []
    summary: Dict[str, dict] = {}
    seq = 0
    for name, runner in SCENARIOS:
        events, metrics, description = runner()
        type_counts: Dict[str, int] = {}
        for event in events:
            seq += 1
            payload = event_to_dict(event)
            etype = str(payload.get("type", "unknown"))
            type_counts[etype] = type_counts.get(etype, 0) + 1
            records.append(
                {
                    "scenario": name,
                    "seq": seq,
                    "event": payload,
                }
            )
        summary[name] = {
            "description": description,
            "event_count": len(events),
            "event_types": type_counts,
            "metrics": metrics,
        }
        print(f"[OK] {name}: {len(events)} 个事件 {type_counts}")

    with events_path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    print(f"事件已写入 {events_path}（{len(records)} 行）")
    print(f"汇总已写入 {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
