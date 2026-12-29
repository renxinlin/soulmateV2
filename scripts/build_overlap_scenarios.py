#!/usr/bin/env python3
"""Build the 2-5 speaker overlap scenario corpus and render timeline diagrams.

Synthesizes deterministic audio for five disjoint-band synthetic voices
(alice/bob/carol registered, dave/robot unregistered), mixes them into
overlapping multi-speaker scenarios (2-5 speakers, different overlap
patterns), runs each mixture through the real ``VoiceInputEngine`` with the
GPU-less simulation backends, and writes:

* ``artifacts/overlap_scenarios/clean/<voice>.wav``       clean reference audio
* ``artifacts/overlap_scenarios/mix/<scenario>.wav``      mixed scenario audio
* ``artifacts/overlap_scenarios/manifest.json``           inputs + expected vs actual
* ``artifacts/overlap_scenarios/diagrams/<scenario>.svg`` time-sound diagrams

Every scenario outcome is asserted against its expected routing, so the
script doubles as a regression check.  The synthetic voices are pure tones;
the corpus validates orchestration / routing / degradation / capacity, not
real model accuracy.
"""

from __future__ import annotations

import argparse
import json
import sys
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
from xml.sax.saxutils import escape as _xml_escape

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rvi import EngineConfig, VoiceInputEngine, VoiceprintRegistry  # noqa: E402
from rvi.backends.aec import LoopbackAec  # noqa: E402
from rvi.backends.sim import (  # noqa: E402
    VOICE_FREQUENCIES,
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
CHUNK_SAMPLES = 320
CLEAN_MS = 2000
TAIL_MS = 1000

KNOWN_VOICES = ("alice", "bob", "carol")
UNKNOWN_VOICES = ("dave", "robot")
VOICES = KNOWN_VOICES + UNKNOWN_VOICES

METRIC_KEYS = (
    "utterances_finalized",
    "utterances_discarded",
    "overlap_utterances",
    "overlap_speakers_detected",
    "overlap_speakers_known",
    "overlap_speakers_covered",
    "uncovered_speakers",
    "coverage_ratio",
    "overlap_segments_emitted",
    "voiceprint_evidences",
    "tse_targets_requested",
    "tse_targets_succeeded",
    "tse_targets_skipped_no_cue",
    "tse_routes",
    "bss_jobs",
    "bss_input_is_residual",
    "bss_sources_returned",
    "bss_routes",
    "bss_known_leakage",
    "bss_recovered_known",
    "raw_fallbacks",
    "asr_requests",
    "asr_requests_tse",
    "asr_requests_bss",
    "asr_requests_raw",
)


# ---------------------------------------------------------------------------
# Scenario definitions
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Clip:
    voice: str
    start_ms: int
    end_ms: int
    text: str


@dataclass(frozen=True)
class Expect:
    """Engine outcome asserted for a scenario (aggregated over its finals)."""

    finals: Tuple[Tuple[str, bool], ...]  # (route_reason, degraded) per turn.final
    tse_speakers: Tuple[str, ...] = ()
    bss_segments: int = 0
    detected: int = 0
    covered: int = 0
    uncovered: int = 0
    missing: Tuple[str, ...] = ()


@dataclass(frozen=True)
class Scenario:
    id: str
    title: str
    enroll: Tuple[str, ...]
    clips: Tuple[Clip, ...]
    expect: Expect


ALL_KNOWN = KNOWN_VOICES

SCENARIOS: Tuple[Scenario, ...] = (
    Scenario(
        id="s01_two_known_staggered",
        title="2 人 · 已知×2 错峰重叠",
        enroll=ALL_KNOWN,
        clips=(
            Clip("alice", 300, 2300, "小伴，帮我查一下明天的天气"),
            Clip("bob", 1300, 3300, "我也想知道会不会下雨"),
        ),
        expect=Expect(
            finals=(("overlap_tse", False),),
            tse_speakers=("alice", "bob"),
            bss_segments=0,
            detected=2,
            covered=2,
        ),
    ),
    Scenario(
        id="s02_known_unknown_staggered",
        title="2 人 · 已知 + 未知 错峰重叠",
        enroll=ALL_KNOWN,
        clips=(
            Clip("alice", 300, 2400, "小伴，打开客厅的灯"),
            Clip("dave", 1200, 3400, "等等，先别开灯"),
        ),
        expect=Expect(
            finals=(("overlap_tse_residual_bss", False),),
            tse_speakers=("alice",),
            bss_segments=1,
            detected=2,
            covered=2,
        ),
    ),
    Scenario(
        id="s03_three_nested",
        title="3 人 · 已知×1 + 未知×2 嵌套重叠",
        enroll=ALL_KNOWN,
        clips=(
            Clip("alice", 300, 3300, "小伴，把今天下午的会议安排念一下"),
            Clip("dave", 1200, 2200, "等等，我先确认下时间"),
            Clip("robot", 1800, 2800, "会议改到四点了"),
        ),
        expect=Expect(
            finals=(("overlap_tse_residual_bss", False),),
            tse_speakers=("alice",),
            bss_segments=2,
            detected=3,
            covered=3,
        ),
    ),
    Scenario(
        id="s04_four_chain",
        title="4 人 · 已知×2 + 未知×2 链式接力",
        enroll=ALL_KNOWN,
        clips=(
            Clip("alice", 300, 1900, "小伴，现在谁在会议室"),
            Clip("bob", 1100, 2900, "我看看日程，十点有评审"),
            Clip("dave", 2600, 4000, "我十点到"),
            Clip("robot", 3400, 4800, "那我也参加"),
        ),
        expect=Expect(
            finals=(("overlap_tse_residual_bss", False),),
            tse_speakers=("alice", "bob"),
            bss_segments=2,
            detected=4,
            covered=4,
        ),
    ),
    Scenario(
        id="s05_five_full_team",
        title="5 人 · 已知×3 + 未知×2 满编接力",
        enroll=ALL_KNOWN,
        clips=(
            Clip("alice", 300, 2100, "小伴，通知一下大家开会"),
            Clip("bob", 1100, 3000, "收到，我马上到"),
            Clip("carol", 2800, 4800, "我在路上了"),
            Clip("dave", 3700, 5500, "帮我留个位置"),
            Clip("robot", 4500, 6100, "会议资料发我一份"),
        ),
        expect=Expect(
            finals=(("overlap_tse_residual_bss", False),),
            tse_speakers=("alice", "bob", "carol"),
            bss_segments=2,
            detected=5,
            covered=5,
        ),
    ),
    Scenario(
        id="s06_five_capacity_overflow",
        title="5 人 · 容量边界：仅 alice 已注册（1 已知 + 4 未知）",
        enroll=("alice",),
        clips=(
            Clip("alice", 300, 2100, "小伴，通知一下大家开会"),
            Clip("bob", 1100, 3000, "收到，我马上到"),
            Clip("carol", 2800, 4800, "我在路上了"),
            Clip("dave", 3700, 5500, "帮我留个位置"),
            Clip("robot", 4500, 6100, "会议资料发我一份"),
        ),
        expect=Expect(
            finals=(("overlap_tse_residual_bss", True),),
            tse_speakers=("alice",),
            bss_segments=2,
            detected=5,
            covered=3,
            uncovered=2,
            missing=("bss",),
        ),
    ),
    Scenario(
        id="s07_three_full_overlap_no_solo",
        title="3 人 · 完全同时重叠（无 600ms 独处证据）",
        enroll=ALL_KNOWN,
        clips=(
            Clip("alice", 300, 2400, "小伴，现在几点了"),
            Clip("bob", 300, 2400, "快三点了"),
            Clip("carol", 300, 2400, "该出发了"),
        ),
        expect=Expect(
            finals=(("overlap_residual_bss", True),),
            tse_speakers=(),
            bss_segments=2,
            detected=3,
            covered=2,
            uncovered=1,
            missing=("bss",),
        ),
    ),
    Scenario(
        id="s08_sequential_baseline",
        title="2 人 · 不重叠基线（顺序发言）",
        enroll=ALL_KNOWN,
        clips=(
            Clip("alice", 300, 1600, "小伴，现在几点了"),
            Clip("bob", 2400, 3800, "快三点了"),
        ),
        expect=Expect(
            finals=(("single_speaker", False), ("single_speaker", False)),
        ),
    ),
)


# ---------------------------------------------------------------------------
# Audio / engine harness
# ---------------------------------------------------------------------------
def scenario_duration_ms(scn: Scenario) -> int:
    return max(c.end_ms for c in scn.clips) + TAIL_MS


def build_mixture(scn: Scenario) -> np.ndarray:
    n = int(round(scenario_duration_ms(scn) * SR / 1000.0))
    mic = np.zeros(n, dtype=np.float32)
    for clip in scn.clips:
        place_voice(mic, clip.voice, clip.start_ms, clip.end_ms, sample_rate=SR)
    return mic


def solo_windows_ms(clips: Sequence[Clip], voice: str) -> List[Tuple[int, int]]:
    """Contiguous windows where ``voice`` is active and nobody else is."""
    windows: List[Tuple[int, int]] = []
    others = [(c.start_ms, c.end_ms) for c in clips if c.voice != voice]
    for clip in (c for c in clips if c.voice == voice):
        segs = [(clip.start_ms, clip.end_ms)]
        for oa, ob in others:
            nxt: List[Tuple[int, int]] = []
            for sa, sb in segs:
                if ob <= sa or oa >= sb:
                    nxt.append((sa, sb))
                    continue
                if oa > sa:
                    nxt.append((sa, oa))
                if ob < sb:
                    nxt.append((ob, sb))
            segs = nxt
        windows.extend(segs)
    return sorted(windows)


def write_wav(path: Path, audio: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(np.asarray(audio, dtype=np.float64), -1.0, 1.0) * 32767.0).astype(
        "<i2"
    )
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())


def diar_script_for(scn: Scenario) -> Tuple[List[Tuple[int, int, int]], Dict[str, int]]:
    slots: Dict[str, int] = {}
    for clip in scn.clips:
        if clip.voice not in slots:
            slots[clip.voice] = len(slots)
    script = [(c.start_ms, c.end_ms, slots[c.voice]) for c in scn.clips]
    return script, slots


def _metric_value(value: object) -> object:
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


def run_scenario(scn: Scenario, mic: np.ndarray) -> dict:
    cfg = EngineConfig()
    vp = SpectralVoiceprintBackend()
    registry = VoiceprintRegistry(
        backend=vp,
        sample_rate=cfg.sample_rate,
        min_enroll_ms=cfg.voiceprint_min_enroll_ms,
        min_rms=cfg.voiceprint_min_rms,
        min_score=cfg.identity_min_score,
        min_margin=cfg.identity_min_margin,
    )
    enroll_ms = max(2000, cfg.voiceprint_min_enroll_ms + 200)
    for voice in scn.enroll:
        registry.enroll(voice, synth_voice(voice, enroll_ms, SR))
    diar_script, _ = diar_script_for(scn)
    asr_script = [(c.voice, c.start_ms, c.end_ms, c.text) for c in scn.clips]
    engine = VoiceInputEngine(
        cfg,
        aec=LoopbackAec(),
        vad=EnergyVadBackend(),
        diarization=ScriptedDiarizationBackend(diar_script),
        asr=ScriptedAsrBackend(asr_script),
        voiceprint=vp,
        tse=SpectralTseBackend(),
        bss=SpectralBssBackend(),
        registry=registry,
    )
    events: List[object] = []
    pos = 0
    while pos < mic.size:
        stop = min(pos + CHUNK_SAMPLES, mic.size)
        events.extend(engine.process_chunk(mic[pos:stop], None, None))
        pos = stop
    events.extend(engine.wait_async(5.0))
    events.extend(engine.close())
    event_dicts = [event_to_dict(e) for e in events]
    finals = [d for d in event_dicts if d.get("type") == "turn.final"]
    snapshot = engine.metrics.snapshot()
    return {
        "events": event_dicts,
        "finals": finals,
        "metrics": {k: _metric_value(snapshot.get(k, 0)) for k in METRIC_KEYS},
    }


def check_expectations(scn: Scenario, result: dict) -> None:
    finals = result["finals"]
    exp = scn.expect
    assert len(finals) == len(exp.finals), (
        f"{scn.id}: expected {len(exp.finals)} turn.final, got {len(finals)}"
    )
    for final, (route, degraded) in zip(finals, exp.finals):
        assert final["route_reason"] == route, (
            f"{scn.id}: route {final['route_reason']!r} != {route!r}"
        )
        assert bool(final["degraded"]) is degraded, (
            f"{scn.id}: degraded {final['degraded']} != {degraded}"
        )
    tse_speakers = tuple(
        seg["speaker_id"]
        for final in finals
        for seg in final.get("segments") or ()
        if seg.get("source") == "tse"
    )
    bss_count = sum(
        1
        for final in finals
        for seg in final.get("segments") or ()
        if seg.get("source") == "bss"
    )
    missing: List[str] = []
    for final in finals:
        for name in final.get("missing_branches") or ():
            if name not in missing:
                missing.append(name)
    m = result["metrics"]
    assert tse_speakers == exp.tse_speakers, (
        f"{scn.id}: tse speakers {tse_speakers} != {exp.tse_speakers}"
    )
    assert bss_count == exp.bss_segments, (
        f"{scn.id}: bss segments {bss_count} != {exp.bss_segments}"
    )
    assert int(m["overlap_speakers_detected"]) == exp.detected, (
        f"{scn.id}: detected {m['overlap_speakers_detected']} != {exp.detected}"
    )
    assert int(m["overlap_speakers_covered"]) == exp.covered, (
        f"{scn.id}: covered {m['overlap_speakers_covered']} != {exp.covered}"
    )
    assert int(m["uncovered_speakers"]) == exp.uncovered, (
        f"{scn.id}: uncovered {m['uncovered_speakers']} != {exp.uncovered}"
    )
    assert tuple(missing) == exp.missing, f"{scn.id}: missing {missing} != {exp.missing}"


# ---------------------------------------------------------------------------
# SVG timeline (time-sound) diagram
# ---------------------------------------------------------------------------
VOICE_COLORS = {
    "alice": "#2563eb",
    "bob": "#7c3aed",
    "carol": "#0e7490",
    "dave": "#ea580c",
    "robot": "#be123c",
}

KIND_STYLE = {
    "tse": {"fill": "#1d4ed8", "label": "#1d4ed8", "text": "#ffffff"},
    "bss": {"fill": "#c2410c", "label": "#c2410c", "text": "#ffffff"},
    "raw": {"fill": "#475569", "label": "#475569", "text": "#ffffff"},
    "uncovered": {
        "fill": "#f8fafc",
        "label": "#94a3b8",
        "text": "#64748b",
        "stroke": "#94a3b8",
    },
}

FONT_FAMILY = (
    "'Microsoft YaHei', 'PingFang SC', 'Noto Sans CJK SC', "
    "'Source Han Sans SC', sans-serif"
)


def _esc(value: object) -> str:
    return _xml_escape(str(value))


def _text_px(text: str, size: float = 12.0) -> float:
    return sum(size * (0.58 if ord(ch) < 128 else 1.0) for ch in text)


def _fit_text(text: str, max_px: float, size: float = 12.0) -> Optional[str]:
    if max_px <= 0 or not text:
        return None
    if _text_px(text, size) <= max_px:
        return text
    budget = max_px - size
    out = ""
    for ch in text:
        if _text_px(out + ch, size) > budget:
            break
        out += ch
    if not out:
        return None
    return out.rstrip() + "…"


def _activity_profile(clips: Sequence[Clip]) -> List[Tuple[int, int, int]]:
    points = sorted({t for c in clips for t in (c.start_ms, c.end_ms)})
    profile: List[Tuple[int, int, int]] = []
    for a, b in zip(points, points[1:]):
        mid = (a + b) / 2.0
        count = sum(1 for c in clips if c.start_ms <= mid < c.end_ms)
        profile.append((a, b, count))
    return profile


def _overlap_regions(clips: Sequence[Clip]) -> List[Tuple[int, int]]:
    regions: List[Tuple[int, int]] = []
    for a, b, count in _activity_profile(clips):
        if count < 2:
            continue
        if regions and regions[-1][1] == a:
            regions[-1] = (regions[-1][0], b)
        else:
            regions.append((a, b))
    return regions


def _text_runs_right_aligned(
    x_right: float, y: float, runs: Sequence[Tuple[str, str, int, float]]
) -> str:
    """Right-aligned multi-style label with explicit x (portable across SVG renderers)."""
    total = sum(_text_px(text, size) for text, _, _, size in runs)
    x = x_right - total
    out = [f'<text x="{x:.1f}" y="{y:.1f}">']
    for text, color, weight, size in runs:
        out.append(
            f'<tspan fill="{color}" font-weight="{weight}" font-size="{size}">'
            f"{_esc(text)}</tspan>"
        )
    out.append("</text>")
    return "".join(out)


def render_scenario_svg(
    scn: Scenario, duration_ms: int, result: dict, out_path: Path
) -> None:
    W = 1240
    LM, RM = 200, 28
    CW = W - LM - RM
    known = set(scn.enroll)
    finals = result["finals"]
    metrics = result["metrics"]
    multi_turn = len(finals) > 1

    def x_of(t: float) -> float:
        return LM + (float(t) / float(duration_ms)) * CW

    # ---- output lane descriptors (straight from the engine result) --------
    out_lanes: List[dict] = []
    for fi, final in enumerate(finals):
        prefix = f"轮{fi + 1} · " if multi_turn else ""
        s_ms = final["speech_start_sample"] * 1000.0 / SR
        e_ms = final["speech_end_sample"] * 1000.0 / SR
        segs = list(final.get("segments") or ())
        if not segs:
            out_lanes.append(
                {
                    "tag": prefix + "单说话人",
                    "kind": "raw",
                    "speaker": str(final.get("speaker_id") or ""),
                    "start_ms": s_ms,
                    "end_ms": e_ms,
                    "text": "「" + str(final.get("text") or "") + "」",
                }
            )
            continue
        for seg in segs:
            kind = str(seg.get("source") or "raw")
            if kind not in KIND_STYLE or kind == "uncovered":
                kind = "raw"
            out_lanes.append(
                {
                    "tag": prefix + kind.upper(),
                    "kind": kind,
                    "speaker": str(seg.get("speaker_id") or ""),
                    "start_ms": s_ms,
                    "end_ms": e_ms,
                    "text": "「" + str(seg.get("text") or "") + "」",
                }
            )
        missing = set(final.get("missing_branches") or ())
        for name in final.get("uncovered_speakers") or ():
            note = (
                "无文本输出（超出残差 BSS 容量上限）"
                if "bss" in missing
                else "无文本输出"
            )
            out_lanes.append(
                {
                    "tag": prefix + "未覆盖",
                    "kind": "uncovered",
                    "speaker": str(name),
                    "start_ms": s_ms,
                    "end_ms": e_ms,
                    "text": note,
                }
            )

    # ---- geometry ---------------------------------------------------------
    voices_present = [v for v in VOICES if any(c.voice == v for c in scn.clips)]
    lane_h = 38
    bar_h = 24
    header_h = 78
    lanes_top = header_h + 26
    input_bottom = lanes_top + len(voices_present) * lane_h
    strip_y = input_bottom + 8
    strip_h = 12
    legend_y = strip_y + strip_h + 15
    sec_b_label_y = legend_y + 22
    out_top = sec_b_label_y + 8
    out_bottom = out_top + len(out_lanes) * lane_h
    axis_y = out_bottom + 12
    axis_label_y = axis_y + 16
    footer_y1 = axis_label_y + 24
    footer_y2 = footer_y1 + 18
    H = int(footer_y2 + 16)

    parts: List[str] = []
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}" font-family="{FONT_FAMILY}">'
    )
    parts.append(f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>')

    # ---- header -----------------------------------------------------------
    parts.append(
        f'<text x="24" y="34" font-size="20" font-weight="700" fill="#0f172a">'
        f"{_esc(scn.id + ' · ' + scn.title)}</text>"
    )
    overlap_finals = [f for f in finals if f.get("overlap")]
    routes: List[str] = []
    for final in finals:
        route = str(final.get("route_reason") or "")
        if route and route not in routes:
            routes.append(route)
    degraded_any = any(bool(f.get("degraded")) for f in finals)
    if overlap_finals:
        detected = int(metrics.get("overlap_speakers_detected", 0))
        covered = int(metrics.get("overlap_speakers_covered", 0))
        cov_text = (
            f"{covered}/{detected}"
            f"（coverage_ratio={float(metrics.get('coverage_ratio', 0.0)):.2f}）"
        )
        ratio_text = f"{float(overlap_finals[0].get('overlap_ratio', 0.0)):.2f}"
    else:
        cov_text = "—"
        ratio_text = "—"
    status_runs = [
        ("route_reason: ", "#64748b", 400),
        (" / ".join(routes) or "—", "#1d4ed8", 600),
        ("   ·   degraded: ", "#64748b", 400),
        (
            "true" if degraded_any else "false",
            "#dc2626" if degraded_any else "#15803d",
            600,
        ),
        ("   ·   覆盖 ", "#64748b", 400),
        (cov_text, "#0f172a", 600),
        ("   ·   重叠帧占比 ", "#64748b", 400),
        (ratio_text, "#0f172a", 600),
    ]
    tspans = "".join(
        f'<tspan fill="{color}" font-weight="{weight}">{_esc(text)}</tspan>'
        for text, color, weight in status_runs
    )
    parts.append(f'<text x="24" y="60" font-size="12.5">{tspans}</text>')

    # ---- gridlines --------------------------------------------------------
    for t in range(1000, duration_ms, 1000):
        gx = x_of(t)
        parts.append(
            f'<line x1="{gx:.1f}" y1="{lanes_top - 2}" x2="{gx:.1f}" '
            f'y2="{axis_y}" stroke="#eef2f7" stroke-width="1"/>'
        )

    # ---- section A: speaker input timeline --------------------------------
    parts.append(
        f'<text x="24" y="{lanes_top - 10}" font-size="13" font-weight="700" '
        f'fill="#0f172a">① 输入：说话人 × 时间（红色底纹 = ≥2 人同时说话的重叠段）</text>'
    )
    for a, b in _overlap_regions(scn.clips):
        xa, xb = x_of(a), x_of(b)
        parts.append(
            f'<rect x="{xa:.1f}" y="{lanes_top - 4}" width="{max(1.5, xb - xa):.1f}" '
            f'height="{input_bottom - lanes_top + 8}" fill="#ef4444" fill-opacity="0.07"/>'
        )
    for i, voice in enumerate(voices_present):
        top = lanes_top + i * lane_h
        cy = top + lane_h / 2.0
        color = VOICE_COLORS.get(voice, "#334155")
        role = "已知（已注册）" if voice in known else "未知（未注册）"
        parts.append(
            _text_runs_right_aligned(
                LM - 12,
                cy + 4.0,
                [
                    (voice, color, 700, 13.0),
                    ("\u00a0·\u00a0" + role, "#64748b", 400, 11.5),
                ],
            )
        )
        for clip in (c for c in scn.clips if c.voice == voice):
            xa, xb = x_of(clip.start_ms), x_of(clip.end_ms)
            parts.append(
                f'<rect x="{xa:.1f}" y="{top + (lane_h - bar_h) / 2:.1f}" '
                f'width="{max(2.0, xb - xa):.1f}" height="{bar_h}" rx="5" '
                f'fill="{color}" fill-opacity="0.92"/>'
            )
            label = _fit_text(clip.text, xb - xa - 16, 12.0)
            if label:
                parts.append(
                    f'<text x="{xa + 8:.1f}" y="{cy + 4:.1f}" font-size="12" '
                    f'fill="#ffffff">{_esc(label)}</text>'
                )

    # ---- overlap profile strip + legend -----------------------------------
    strip_colors = {
        1: "#cbd5e1",
        2: "#fca5a5",
        3: "#f87171",
        4: "#dc2626",
        5: "#991b1b",
    }
    parts.append(
        f'<text x="{LM - 12}" y="{strip_y + strip_h - 1}" font-size="11" '
        f'fill="#64748b" text-anchor="end">同时说话人数</text>'
    )
    for a, b, count in _activity_profile(scn.clips):
        if count <= 0:
            continue
        xa, xb = x_of(a), x_of(b)
        fill = strip_colors.get(min(count, 5), "#991b1b")
        parts.append(
            f'<rect x="{xa:.1f}" y="{strip_y}" width="{max(1.5, xb - xa):.1f}" '
            f'height="{strip_h}" fill="{fill}"/>'
        )
    lx = float(LM)
    for count, label in ((1, "单人"), (2, "2 人重叠"), (3, "3 人重叠"), (4, "≥4 人重叠")):
        fill = strip_colors[count]
        parts.append(
            f'<rect x="{lx:.1f}" y="{legend_y - 9}" width="14" height="10" rx="2" '
            f'fill="{fill}"/>'
        )
        parts.append(
            f'<text x="{lx + 18:.1f}" y="{legend_y}" font-size="11" '
            f'fill="#64748b">{_esc(label)}</text>'
        )
        lx += 18 + _text_px(label, 11.0) + 18

    # ---- section B: TSE / BSS branch outputs ------------------------------
    parts.append(
        f'<text x="24" y="{sec_b_label_y}" font-size="13" font-weight="700" '
        f'fill="#0f172a">② 输出：TSE / BSS / RAW 分支结果（引擎实际 turn.final）</text>'
    )
    for i, lane in enumerate(out_lanes):
        top = out_top + i * lane_h
        cy = top + lane_h / 2.0
        style = KIND_STYLE[lane["kind"]]
        parts.append(
            _text_runs_right_aligned(
                LM - 12,
                cy + 4.0,
                [
                    (lane["tag"], style["label"], 700, 12.5),
                    ("\u00a0→\u00a0" + lane["speaker"], "#64748b", 400, 12.5),
                ],
            )
        )
        xa, xb = x_of(lane["start_ms"]), x_of(lane["end_ms"])
        w = max(2.0, xb - xa)
        y_top = top + (lane_h - bar_h) / 2.0
        if lane["kind"] == "uncovered":
            parts.append(
                f'<rect x="{xa:.1f}" y="{y_top:.1f}" width="{w:.1f}" height="{bar_h}" '
                f'rx="5" fill="{style["fill"]}" stroke="{style["stroke"]}" '
                f'stroke-dasharray="5 4" stroke-width="1.2"/>'
            )
        else:
            parts.append(
                f'<rect x="{xa:.1f}" y="{y_top:.1f}" width="{w:.1f}" height="{bar_h}" '
                f'rx="5" fill="{style["fill"]}" fill-opacity="0.94"/>'
            )
        label = _fit_text(lane["text"], w - 16, 12.0)
        if label:
            parts.append(
                f'<text x="{xa + 8:.1f}" y="{cy + 4:.1f}" font-size="12" '
                f'fill="{style["text"]}">{_esc(label)}</text>'
            )

    # ---- time axis --------------------------------------------------------
    parts.append(
        f'<line x1="{LM}" y1="{axis_y}" x2="{LM + CW}" y2="{axis_y}" '
        f'stroke="#94a3b8" stroke-width="1"/>'
    )
    for t in range(0, duration_ms + 1, 500):
        gx = x_of(t)
        major = t % 1000 == 0
        parts.append(
            f'<line x1="{gx:.1f}" y1="{axis_y}" x2="{gx:.1f}" '
            f'y2="{axis_y + (6 if major else 3)}" stroke="#94a3b8" stroke-width="1"/>'
        )
        if major:
            parts.append(
                f'<text x="{gx:.1f}" y="{axis_label_y}" font-size="11" '
                f'fill="#64748b" text-anchor="middle">{t // 1000}s</text>'
            )

    # ---- footer metrics ---------------------------------------------------
    missing_all: List[str] = []
    uncovered_all: List[str] = []
    for final in finals:
        for name in final.get("missing_branches") or ():
            if name not in missing_all:
                missing_all.append(name)
        for name in final.get("uncovered_speakers") or ():
            if name not in uncovered_all:
                uncovered_all.append(name)
    m = metrics
    line1 = (
        f"TSE 目标: 请求 {m.get('tse_targets_requested', 0)} / 成功 {m.get('tse_targets_succeeded', 0)}"
        f" / 路段 {m.get('tse_routes', 0)}"
        f"   ·   BSS 作业 {m.get('bss_jobs', 0)}（残差输入 {m.get('bss_input_is_residual', 0)}）"
        f" → 返回 {m.get('bss_sources_returned', 0)} 路 / 路段 {m.get('bss_routes', 0)}"
        f"   ·   已知泄漏丢弃 {m.get('bss_known_leakage', 0)}"
        f"   ·   BSS 反查恢复已知 {m.get('bss_recovered_known', 0)}"
        f"   ·   ASR 请求 {m.get('asr_requests', 0)}"
        f"（tse {m.get('asr_requests_tse', 0)} / bss {m.get('asr_requests_bss', 0)}"
        f" / raw {m.get('asr_requests_raw', 0)}）"
    )
    line2 = (
        f"voiceprint_evidences {m.get('voiceprint_evidences', 0)}"
        f"   ·   raw_fallbacks {m.get('raw_fallbacks', 0)}"
        f"   ·   missing_branches {missing_all}"
        f"   ·   uncovered_speakers {uncovered_all}"
    )
    parts.append(
        f'<text x="24" y="{footer_y1:.1f}" font-size="11.5" fill="#334155">{_esc(line1)}</text>'
    )
    parts.append(
        f'<text x="24" y="{footer_y2:.1f}" font-size="11.5" fill="#334155">{_esc(line2)}</text>'
    )
    parts.append("</svg>")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        default=str(ROOT / "artifacts" / "overlap_scenarios"),
        help="output directory (wav / manifest / diagrams)",
    )
    args = parser.parse_args(argv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    voices_meta: Dict[str, dict] = {}
    for voice in VOICES:
        audio = synth_voice(voice, CLEAN_MS, SR)
        rel = f"clean/{voice}.wav"
        write_wav(out_dir / rel, audio)
        voices_meta[voice] = {
            "role": "known" if voice in KNOWN_VOICES else "unknown",
            "frequencies_hz": list(VOICE_FREQUENCIES[voice]),
            "clean_audio": rel,
            "clean_duration_ms": CLEAN_MS,
        }

    manifest: Dict[str, object] = {
        "generated_by": "scripts/build_overlap_scenarios.py",
        "description": (
            "5 disjoint-band synthetic voices (known=alice/bob/carol, "
            "unknown=dave/robot) mixed into 2-5 speaker overlap scenarios; "
            "expected routing asserted against real VoiceInputEngine output."
        ),
        "sample_rate": SR,
        "voices": voices_meta,
        "enrollment_note": (
            "默认声纹库注册 alice/bob/carol 的 clean 音频（2000ms）；"
            "dave/robot 未注册，只能由残差 BSS 产出"
        ),
        "scenarios": [],
    }
    scenarios_out: List[dict] = manifest["scenarios"]  # type: ignore[assignment]

    for scn in SCENARIOS:
        duration_ms = scenario_duration_ms(scn)
        mic = build_mixture(scn)
        rel_mix = f"mix/{scn.id}.wav"
        write_wav(out_dir / rel_mix, mic)
        diar_script, slot_map = diar_script_for(scn)
        result = run_scenario(scn, mic)
        check_expectations(scn, result)
        diagram_rel = f"diagrams/{scn.id}.svg"
        render_scenario_svg(scn, duration_ms, result, out_dir / diagram_rel)
        present = sorted({c.voice for c in scn.clips}, key=VOICES.index)
        scenarios_out.append(
            {
                "id": scn.id,
                "title": scn.title,
                "duration_ms": duration_ms,
                "enroll": list(scn.enroll),
                "known_voices": [v for v in present if v in scn.enroll],
                "unknown_voices": [v for v in present if v not in scn.enroll],
                "audio": rel_mix,
                "diagram": diagram_rel,
                "clips": [
                    {
                        "voice": c.voice,
                        "start_ms": c.start_ms,
                        "end_ms": c.end_ms,
                        "known": c.voice in scn.enroll,
                        "text": c.text,
                    }
                    for c in scn.clips
                ],
                "solo_windows_ms": {
                    v: [[a, b] for a, b in solo_windows_ms(scn.clips, v)]
                    for v in present
                },
                "overlap_regions_ms": [
                    [a, b] for a, b in _overlap_regions(scn.clips)
                ],
                "diar_slots": slot_map,
                "diar_script": [[a, b, s] for a, b, s in diar_script],
                "asr_script": [
                    [c.voice, c.start_ms, c.end_ms, c.text] for c in scn.clips
                ],
                "expected": {
                    "finals": [
                        {"route_reason": r, "degraded": d} for r, d in scn.expect.finals
                    ],
                    "tse_speakers": list(scn.expect.tse_speakers),
                    "bss_segments": scn.expect.bss_segments,
                    "detected": scn.expect.detected,
                    "covered": scn.expect.covered,
                    "uncovered": scn.expect.uncovered,
                    "missing": list(scn.expect.missing),
                },
                "result": result,
            }
        )
        final0 = result["finals"][0]
        segs = final0.get("segments") or ()
        seg_desc = ", ".join(f"{s['speaker_id']}[{s['source']}]" for s in segs)
        print(
            f"[ok] {scn.id}: {final0['route_reason']} degraded={final0['degraded']} "
            f"segments=[{seg_desc}] uncovered={list(final0.get('uncovered_speakers') or ())}"
        )

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"wrote {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
