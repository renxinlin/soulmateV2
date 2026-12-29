"""Streaming single-microphone multi-speaker voice input engine."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from ..audio import AudioRingBuffer, rms
from ..backends.base import (
    AecBackend,
    AsrBackend,
    BssBackend,
    DiarizationBackend,
    TranscriptCorrector,
    TseBackend,
    VadBackend,
    VoiceprintBackend,
)
from ..config import EngineConfig
from ..types import (
    AsrResult,
    BargeInCandidateEvent,
    BssCapability,
    BssSource,
    CorrectionContext,
    DiarizationResult,
    IdentificationResult,
    SpeakerSegment,
    SpeechStartedEvent,
    TseCapability,
    TseTargetResult,
    TurnFinalEvent,
    UtteranceDiscardedEvent,
    VadFrame,
)
from .executors import (
    TIMEOUT,
    AsrExecutor,
    AsrTask,
    SeparationScheduler,
    call_with_timeout,
)
from .metrics import Metrics
from .overlap import (
    ActiveSpeakerSet,
    ResidualBuilder,
    SpeakerRef,
    audio_active_ms,
)
from .registry import VoiceprintRegistry
from .tracks import SpeakerTrack, TrackManager


@dataclass
class _Utterance:
    utt_id: str
    start_sample: int
    speech_start_sample: int
    last_speech_end_sample: int
    speech_samples: int = 0
    silence_run_samples: int = 0
    barge_in_emitted: bool = False
    tts_active_at_start: bool = False


@dataclass
class _OverlapJob:
    utt_id: str
    clean_audio: np.ndarray
    audio_start: int
    audio_end: int
    start_sample: int
    end_sample: int
    speech_start_sample: int
    speech_end_sample: int
    overlap_ratio: float
    active_set: ActiveSpeakerSet
    dominant_slot: Optional[int]
    recent_context: Tuple[str, ...]
    deadline: float


@dataclass
class _TseCandidate:
    ref: SpeakerRef
    task: AsrTask


@dataclass
class _BssCandidate:
    index: int
    source_id: str
    matched_speaker_id: Optional[str]
    confidence: float
    quality: float
    task: AsrTask


@dataclass
class _RawCandidate:
    task: AsrTask


@dataclass
class _DroppedOverlap:
    job: _OverlapJob
    task: AsrTask
    deadline: float


class VoiceInputEngine:
    def __init__(
        self,
        config: Optional[EngineConfig] = None,
        *,
        aec: AecBackend,
        vad: VadBackend,
        diarization: DiarizationBackend,
        asr: AsrBackend,
        voiceprint: Optional[VoiceprintBackend] = None,
        tse: Optional[TseBackend] = None,
        bss: Optional[BssBackend] = None,
        registry: Optional[VoiceprintRegistry] = None,
        metrics: Optional[Metrics] = None,
        corrector: Optional[TranscriptCorrector] = None,
    ) -> None:
        if aec is None or vad is None or diarization is None or asr is None:
            raise ValueError("aec, vad, diarization and asr backends are required")
        self.config = config or EngineConfig()
        cfg = self.config
        if cfg.llm_correction_enabled and corrector is None:
            raise ValueError(
                "llm_correction_enabled=True requires a corrector; pass "
                "corrector=build_llm_corrector(config) or use build_local_engine()"
            )
        self.aec = aec
        self.vad = vad
        self.diarization = diarization
        self.asr = asr
        self.voiceprint = voiceprint
        self.tse = tse
        self.bss = bss
        self.corrector = corrector
        self._context_lock = threading.Lock()
        self._recent_transcripts: Deque[str] = deque(
            maxlen=max(0, int(cfg.llm_context_turns))
        )
        self._correction_glossary: Tuple[str, ...] = tuple(
            dict.fromkeys(cfg.llm_glossary)
        )
        if registry is None and voiceprint is not None:
            registry = VoiceprintRegistry(
                backend=voiceprint,
                sample_rate=cfg.sample_rate,
                min_enroll_ms=cfg.voiceprint_min_enroll_ms,
                min_rms=cfg.voiceprint_min_rms,
                min_score=cfg.identity_min_score,
                min_margin=cfg.identity_min_margin,
            )
        self.registry = registry
        self.metrics = metrics or Metrics()
        self.tracks = TrackManager(cfg.max_speakers)

        self._clean_ring = AudioRingBuffer(cfg.ring_samples)
        self._raw_ring = AudioRingBuffer(cfg.ring_samples)
        self._next_sample = 0
        self._utt_counter = 0
        self._current_utterance: Optional[_Utterance] = None
        self._no_pre_roll_next = False

        # Echo / TTS state
        self._tts_active = False
        self._echo_hold_until = 0
        self._echo_risk: Dict[int, bool] = {}
        self._frame_tts: Dict[int, bool] = {}

        # Diarization / evidence state
        self._diar_buffer = np.zeros(0, dtype=np.float32)
        self._diar_buffer_start: Optional[int] = None
        self._diar_history: Dict[int, Tuple[np.ndarray, int]] = {}
        self._evidence_slot: Optional[int] = None
        self._evidence_start = 0
        self._evidence_end = 0
        self._evidence_len = 0

        # Overlap / branch ASR execution
        self._residual_builder = ResidualBuilder(
            min_score=cfg.tse_residual_min_score,
            gain_mode=cfg.residual_gain_mode,
            gain_min=cfg.residual_cancel_gain_min,
            gain_max=cfg.residual_cancel_gain_max,
            min_rms=cfg.residual_min_rms,
            min_ms=cfg.residual_min_ms,
            sample_rate=cfg.sample_rate,
            frame_ms=cfg.frame_ms,
        )
        self._asr_executor = AsrExecutor(
            asr,
            sample_rate=cfg.sample_rate,
            max_concurrency=cfg.asr_max_concurrency,
            metrics=self.metrics,
        )
        self._overlap_cond = threading.Condition()
        self._overlap_results: Deque[List[object]] = deque()
        self._overlap_pending = 0
        self._dropped_jobs: List[_DroppedOverlap] = []
        self._closing_no_wait = False
        self._scheduler: Optional[SeparationScheduler] = None
        if cfg.bss_async:
            self._scheduler = SeparationScheduler(
                self._overlap_worker,
                max_queue_size=cfg.bss_queue_size,
                on_drop=self._on_overlap_job_dropped,
            )

        self._closed = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    @property
    def next_sample(self) -> int:
        return self._next_sample

    @property
    def pending_bss_jobs(self) -> int:
        with self._overlap_cond:
            return self._overlap_pending

    @property
    def pending_overlap_jobs(self) -> int:
        with self._overlap_cond:
            return self._overlap_pending

    def enroll(
        self,
        speaker_id: str,
        audio: np.ndarray,
        echo_active: bool = False,
        overlap: bool = False,
    ):
        if self.registry is None:
            raise RuntimeError("voiceprint registry is not configured")
        return self.registry.enroll(
            speaker_id, audio, echo_active=echo_active, overlap=overlap
        )

    def set_tts_active(self, active: bool) -> None:
        if self._closed:
            raise RuntimeError("engine is closed")
        active = bool(active)
        if self._tts_active and not active:
            self._echo_hold_until = max(
                self._echo_hold_until, self._next_sample + self.config.echo_tail_samples
            )
        self._tts_active = active

    def process_chunk(
        self,
        mic: np.ndarray,
        ref: Optional[np.ndarray] = None,
        tts_active: Optional[bool] = None,
    ) -> List[object]:
        if self._closed:
            raise RuntimeError("engine is closed")
        t0 = time.perf_counter()
        cfg = self.config
        mic_arr = np.asarray(mic, dtype=np.float32)
        if mic_arr.ndim != 1:
            raise ValueError("mic must be a mono 1-D array")
        if mic_arr.size == 0:
            raise ValueError("mic chunk must be non-empty")
        if mic_arr.size % cfg.frame_samples != 0:
            raise ValueError(
                f"mic chunk length {mic_arr.size} must be a multiple of "
                f"frame_samples={cfg.frame_samples}"
            )
        if not np.all(np.isfinite(mic_arr)):
            raise ValueError("mic contains non-finite samples")
        mic_arr = np.array(mic_arr, dtype=np.float32, copy=True)

        ref_arr: Optional[np.ndarray] = None
        if ref is not None:
            ref_arr = np.asarray(ref, dtype=np.float32)
            if ref_arr.ndim != 1 or ref_arr.size != mic_arr.size:
                raise ValueError("ref must be mono 1-D with the same length as mic")
            if not np.all(np.isfinite(ref_arr)):
                raise ValueError("ref contains non-finite samples")
            ref_arr = np.array(ref_arr, dtype=np.float32, copy=True)

        if tts_active is None:
            tts = self._tts_active
        else:
            tts = bool(tts_active)

        events: List[object] = []
        chunk_start = self._next_sample
        chunk_end = chunk_start + int(mic_arr.size)
        assert chunk_start == (
            self._clean_ring.latest_sample if self._clean_ring.total_samples else 0
        )

        # TTS state transitions and echo tail gating (AEC only; no Floor).
        prev_tts = self._tts_active
        if prev_tts and not tts:
            self._echo_hold_until = max(
                self._echo_hold_until, chunk_start + cfg.echo_tail_samples
            )
        self._tts_active = tts
        if tts and ref_arr is None:
            # Half-duplex fallback: suppress all frames while TTS plays.
            self._echo_hold_until = max(self._echo_hold_until, chunk_end)

        # ---- AEC ---------------------------------------------------------
        try:
            aec_res = self.aec.process(mic_arr, ref_arr, tts, cfg.sample_rate)
            clean = np.asarray(aec_res.clean, dtype=np.float32)
            if clean.ndim != 1 or clean.size != mic_arr.size:
                raise ValueError("AEC clean output must match mic length")
            if not np.all(np.isfinite(clean)):
                raise ValueError("AEC clean output contains non-finite samples")
            echo_active = bool(aec_res.echo_active)
        except Exception:
            self.metrics.inc("aec_errors")
            clean = mic_arr.copy()
            echo_active = bool(tts)

        self._clean_ring.append(clean, chunk_start)
        self._raw_ring.append(mic_arr, chunk_start)
        self._next_sample = chunk_end

        # ---- Frame loop: VAD + endpointing ---------------------------------
        n_frames = mic_arr.size // cfg.frame_samples
        for i in range(n_frames):
            f_start = chunk_start + i * cfg.frame_samples
            f_end = f_start + cfg.frame_samples
            risk = bool(echo_active) or (f_start < self._echo_hold_until)
            self._echo_risk[f_start] = risk
            self._frame_tts[f_start] = tts
            frame = clean[f_start - chunk_start : f_end - chunk_start]
            vf = self.vad.process_frame(frame, f_start, f_end, risk)
            if vf is not None:
                self._handle_vad_frame(vf, events)

        # ---- Diarization chunks -------------------------------------------
        if self._diar_buffer.size == 0:
            self._diar_buffer_start = chunk_start
        self._diar_buffer = np.concatenate([self._diar_buffer, clean])
        self._process_diar_buffer(events)

        # ---- Converged overlap results / dropped-branch raw fallback ------
        events.extend(self._drain_overlap_results())
        events.extend(self._poll_dropped_jobs())

        # ---- Prune bounded histories --------------------------------------
        self._prune(chunk_end)

        # ---- Metrics -------------------------------------------------------
        dt = time.perf_counter() - t0
        self.metrics.inc("chunks_processed")
        self.metrics.add("audio_seconds", mic_arr.size / float(cfg.sample_rate))
        self.metrics.add("process_seconds", dt)
        prev_max = self.metrics.get("max_chunk_seconds", 0.0)
        if dt > prev_max:
            self.metrics.set("max_chunk_seconds", dt)
        return events

    def wait_async(self, timeout: float = 5.0) -> List[object]:
        deadline = time.monotonic() + max(0.0, float(timeout))
        events: List[object] = []
        while True:
            events.extend(self._drain_overlap_results())
            events.extend(self._poll_dropped_jobs())
            with self._overlap_cond:
                pending = self._overlap_pending
            if pending <= 0:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            with self._overlap_cond:
                if self._overlap_pending > 0:
                    self._overlap_cond.wait(min(remaining, 0.05))
        events.extend(self._drain_overlap_results())
        events.extend(self._poll_dropped_jobs())
        return events

    def close(self, wait_async: bool = True) -> List[object]:
        if self._closed:
            return []
        cfg = self.config
        events: List[object] = []

        pending_vad = self.vad.flush() or []
        # Flush diarization before handling trailing VAD frames so diar
        # history covers the utterance tail for overlap statistics.
        self._flush_diar()
        for vf in pending_vad:
            self._handle_vad_frame(vf, events)

        if self._current_utterance is not None:
            utt = self._current_utterance
            self._current_utterance = None
            speech_end = utt.last_speech_end_sample
            end_sample = min(speech_end + cfg.post_roll_samples, self._next_sample)
            self._finalize_utterance(
                utt,
                speech_end=speech_end,
                end_sample=end_sample,
                reason="stream_end",
                events=events,
            )

        if wait_async:
            wait_timeout = max(
                10.0, cfg.overlap_join_timeout_ms / 1000.0 + 2.0
            )
            events.extend(self.wait_async(timeout=wait_timeout))
            events.extend(self._poll_dropped_jobs())
            with self._overlap_cond:
                leftover = list(self._dropped_jobs)
                self._dropped_jobs.clear()
            for rec in leftover:
                self._asr_executor.cancel(rec.task)
                self.metrics.inc("overlap_branch_timeouts")
                self.metrics.inc("utterances_discarded")
                self._record_dropped_discard_coverage(rec.job)
                events.append(
                    UtteranceDiscardedEvent(
                        utt_id=rec.job.utt_id,
                        start_sample=rec.job.start_sample,
                        end_sample=rec.job.end_sample,
                        reason="overlap_join_timeout",
                    )
                )
                self._finish_overlap_pending()
            if self._scheduler is not None:
                self._scheduler.close(wait=True, timeout=2.0)
            events.extend(self._drain_overlap_results())
            self._asr_executor.close(cancel_pending=True)
            with self._overlap_cond:
                self._overlap_pending = 0
                self._overlap_cond.notify_all()
        else:
            events.extend(self._drain_overlap_results())
            self._closing_no_wait = True
            with self._overlap_cond:
                dropped = list(self._dropped_jobs)
                self._dropped_jobs.clear()
                self._overlap_results.clear()
                self._overlap_pending = 0
                self._overlap_cond.notify_all()
            for rec in dropped:
                self._asr_executor.cancel(rec.task)
            if self._scheduler is not None:
                self._scheduler.close(wait=False)
            self._asr_executor.close(cancel_pending=True)
            events.extend(self._drain_overlap_results())

        self._closed = True
        return events

    # ------------------------------------------------------------------
    # VAD / endpoint state machine
    # ------------------------------------------------------------------
    def _handle_vad_frame(self, vf: VadFrame, events: List[object]) -> None:
        cfg = self.config
        risk = bool(self._echo_risk.get(vf.start_sample, False))
        effective = bool(vf.is_speech) and not risk
        if risk and vf.is_speech:
            self.metrics.inc("echo_suppressed_frames")
        frame_len = max(0, int(vf.end_sample) - int(vf.start_sample))

        if self._current_utterance is None:
            if effective:
                self._start_utterance(vf, events)
            return

        utt = self._current_utterance
        if effective:
            utt.silence_run_samples = 0
            if vf.end_sample > utt.last_speech_end_sample:
                utt.last_speech_end_sample = int(vf.end_sample)
            utt.speech_samples += frame_len
            if not utt.barge_in_emitted and bool(
                self._frame_tts.get(vf.start_sample, False)
            ):
                utt.barge_in_emitted = True
                events.append(
                    BargeInCandidateEvent(
                        utt_id=utt.utt_id,
                        at_sample=int(vf.start_sample),
                        tts_active=True,
                    )
                )
                self.metrics.inc("barge_in_candidates")
            if (
                utt.last_speech_end_sample - utt.speech_start_sample
                >= cfg.max_utterance_samples
            ):
                self._current_utterance = None
                self._finalize_utterance(
                    utt,
                    speech_end=utt.last_speech_end_sample,
                    end_sample=utt.last_speech_end_sample,
                    reason="max_length",
                    events=events,
                )
                self._no_pre_roll_next = True
        else:
            utt.silence_run_samples += frame_len
            if utt.silence_run_samples >= cfg.end_silence_samples:
                speech_end = utt.last_speech_end_sample
                end_sample = min(
                    speech_end + cfg.post_roll_samples,
                    int(vf.end_sample),
                    self._next_sample,
                )
                self._current_utterance = None
                self._finalize_utterance(
                    utt,
                    speech_end=speech_end,
                    end_sample=end_sample,
                    reason="end_silence",
                    events=events,
                )

    def _start_utterance(self, vf: VadFrame, events: List[object]) -> None:
        cfg = self.config
        speech_start = int(vf.start_sample)
        if self._no_pre_roll_next:
            start_sample = speech_start
            self._no_pre_roll_next = False
        else:
            start_sample = max(0, speech_start - cfg.pre_roll_samples)
        tts_at_start = bool(self._frame_tts.get(vf.start_sample, False))
        self._utt_counter += 1
        utt = _Utterance(
            utt_id=f"utt_{self._utt_counter:04d}",
            start_sample=start_sample,
            speech_start_sample=speech_start,
            last_speech_end_sample=int(vf.end_sample),
            speech_samples=max(0, int(vf.end_sample) - speech_start),
            tts_active_at_start=tts_at_start,
        )
        self._current_utterance = utt
        events.append(
            SpeechStartedEvent(
                utt_id=utt.utt_id,
                start_sample=start_sample,
                tts_active=tts_at_start,
            )
        )
        if tts_at_start:
            utt.barge_in_emitted = True
            events.append(
                BargeInCandidateEvent(
                    utt_id=utt.utt_id,
                    at_sample=speech_start,
                    tts_active=True,
                )
            )
            self.metrics.inc("barge_in_candidates")

    # ------------------------------------------------------------------
    # Diarization / tracks / evidence
    # ------------------------------------------------------------------
    def _process_diar_buffer(self, events: List[object]) -> None:
        cfg = self.config
        while self._diar_buffer.size >= cfg.diar_chunk_samples:
            chunk = self._diar_buffer[: cfg.diar_chunk_samples].copy()
            start = self._diar_buffer_start if self._diar_buffer_start is not None else 0
            self._diar_buffer = self._diar_buffer[cfg.diar_chunk_samples :].copy()
            self._diar_buffer_start = start + cfg.diar_chunk_samples
            results = self.diarization.process_chunk(chunk, start, is_final=False)
            self._handle_diar_results(results)

    def _flush_diar(self) -> None:
        try:
            if self._diar_buffer.size > 0:
                chunk = self._diar_buffer.copy()
                start = (
                    self._diar_buffer_start
                    if self._diar_buffer_start is not None
                    else 0
                )
                self._diar_buffer = np.zeros(0, dtype=np.float32)
                self._diar_buffer_start = None
                results = self.diarization.process_chunk(chunk, start, is_final=True)
                self._handle_diar_results(results)
            results = self.diarization.flush()
            self._handle_diar_results(results)
        except Exception:
            self.metrics.inc("diar_flush_errors")

    def _handle_diar_results(self, results: Optional[List[DiarizationResult]]) -> None:
        cfg = self.config
        if not results:
            return
        for res in results:
            probs = np.asarray(res.probs, dtype=np.float32)
            if probs.ndim != 2:
                raise ValueError(f"diarization probs must be 2-D, got {probs.shape}")
            if probs.shape[0] == 0:
                continue
            if not np.all(np.isfinite(probs)):
                raise ValueError("diarization probs contain non-finite values")
            if probs.shape[1] > cfg.max_speakers:
                probs = probs[:, : cfg.max_speakers]
            if probs.shape[1] == 0:
                continue
            hop = int(res.frame_hop_samples)
            if hop <= 0:
                raise ValueError("frame_hop_samples must be positive")
            for i in range(probs.shape[0]):
                ts = int(res.start_sample) + i * hop
                row = probs[i].copy()
                self._diar_history[ts] = (row, hop)
                risk = bool(self._echo_risk.get(ts, False))
                active = np.flatnonzero(row >= cfg.diar_active_threshold)
                for slot_raw in active:
                    slot = int(slot_raw)
                    self.tracks.get_or_create(slot, at_sample=ts)
                    self.tracks.touch(slot, ts + hop)
                    if not risk:
                        self.tracks.add_clean_speech(slot, hop)
                if len(active) == 1 and not risk and self.voiceprint is not None:
                    slot = int(active[0])
                    if self._evidence_slot == slot and self._evidence_end == ts:
                        self._evidence_end = ts + hop
                        self._evidence_len += hop
                    else:
                        self._evidence_slot = slot
                        self._evidence_start = ts
                        self._evidence_end = ts + hop
                        self._evidence_len = hop
                    if self._evidence_len >= cfg.evidence_samples:
                        start = self._evidence_end - cfg.evidence_samples
                        audio: Optional[np.ndarray] = None
                        try:
                            audio = self._clean_ring.get(start, self._evidence_end)
                        except IndexError:
                            audio = None
                        if audio is not None:
                            try:
                                embedding = self.voiceprint.extract(
                                    audio, cfg.sample_rate
                                )
                                self._record_evidence(slot, embedding)
                            except Exception:
                                self.metrics.inc("voiceprint_errors")
                        self._reset_evidence_run()
                else:
                    self._reset_evidence_run()

    def _reset_evidence_run(self) -> None:
        self._evidence_slot = None
        self._evidence_start = 0
        self._evidence_end = 0
        self._evidence_len = 0

    def _record_evidence(self, slot: int, embedding: np.ndarray) -> None:
        ident = (
            self.registry.identify(embedding)
            if self.registry is not None
            else IdentificationResult(None, 0.0, 0.0, 0.0, False)
        )
        self.tracks.add_evidence(slot, embedding, ident)
        self.metrics.inc("voiceprint_evidences")

    def _diar_summary(
        self, speech_start: int, speech_end: int
    ) -> Tuple[bool, float, Optional[int]]:
        cfg = self.config
        rows = [
            (ts, item)
            for ts, item in self._diar_history.items()
            if speech_start <= ts < speech_end
        ]
        if not rows:
            return False, 0.0, None
        rows.sort(key=lambda pair: pair[0])
        prob_sum: Optional[np.ndarray] = None
        overlap_frames = 0
        hop = rows[0][1][1]
        for _, (row, row_hop) in rows:
            if prob_sum is None:
                prob_sum = row.astype(np.float64).copy()
                hop = row_hop
            else:
                if row.size != prob_sum.size:
                    continue
                prob_sum += row.astype(np.float64)
            if int((row >= cfg.diar_active_threshold).sum()) >= 2:
                overlap_frames += 1
        total = len(rows)
        ratio = float(overlap_frames) / float(total)
        overlap = bool(
            ratio >= cfg.overlap_ratio_threshold
            and overlap_frames * hop >= cfg.overlap_min_samples
        )
        dominant_slot = int(np.argmax(prob_sum)) if prob_sum is not None else None
        return overlap, ratio, dominant_slot

    def _build_active_speakers(
        self,
        speech_start: int,
        speech_end: int,
        dominant_slot: Optional[int],
    ) -> ActiveSpeakerSet:
        cfg = self.config
        rows = [
            (ts, item)
            for ts, item in self._diar_history.items()
            if speech_start <= ts < speech_end
        ]
        active_ms: Dict[int, int] = {}
        prob_sum: Dict[int, float] = {}
        for _, (row, hop) in rows:
            arr = np.asarray(row, dtype=np.float32)
            if arr.ndim != 1 or arr.size == 0:
                continue
            hop_ms = max(1, int(round(hop * 1000.0 / float(cfg.sample_rate))))
            for slot_raw in np.flatnonzero(arr >= cfg.diar_active_threshold):
                slot = int(slot_raw)
                if slot >= cfg.max_speakers:
                    continue
                active_ms[slot] = active_ms.get(slot, 0) + hop_ms
                prob_sum[slot] = prob_sum.get(slot, 0.0) + float(arr[slot])
        slots = [
            slot
            for slot, ms in active_ms.items()
            if ms >= cfg.speaker_min_active_ms
        ]
        limit = min(cfg.max_speakers, cfg.overlap_max_speakers)
        slots.sort(key=lambda s: (-active_ms[s], -prob_sum[s], s))
        slots = slots[:limit]

        refs: List[SpeakerRef] = []
        for slot in slots:
            track = self.tracks.get(slot)
            if track is None:
                track = self.tracks.get_or_create(slot, at_sample=speech_start)
            confirmed = bool(
                track.resolved
                and track.speaker_id
                and float(track.identity_confidence) >= cfg.identity_min_score
            )
            speaker_id: Optional[str] = None
            identity_conf = 0.0
            cue: Optional[np.ndarray] = None
            cue_source = "none"
            if confirmed and track.speaker_id:
                speaker_id = track.speaker_id
                identity_conf = float(track.identity_confidence)
                if cfg.tse_use_enrolled_cue and self.registry is not None:
                    try:
                        candidate = self.registry.cue_for(
                            speaker_id, query=track.embedding
                        )
                    except Exception:
                        candidate = None
                    cue = self._valid_cue(candidate)
                    if cue is not None:
                        cue_source = "registry"
                if cue is None and track.embedding is not None:
                    cue = self._valid_cue(track.embedding)
                    if cue is not None:
                        cue_source = "track"
            key = (
                speaker_id
                if confirmed and speaker_id
                else f"slot:{slot}"
            )
            refs.append(
                SpeakerRef(
                    key=key,
                    slot=slot,
                    speaker_id=speaker_id,
                    track_id=track.track_id,
                    voiceprint_confirmed=confirmed,
                    cue=cue,
                    identity_confidence=identity_conf,
                    active_ms=active_ms[slot],
                    prob_sum=prob_sum[slot],
                    is_dominant=(slot == dominant_slot),
                    cue_source=cue_source,
                    label=track.label,
                )
            )
        refs.sort(key=lambda ref: ref.sort_key)
        return ActiveSpeakerSet(
            speakers=tuple(refs),
            detected=len(refs),
            dominant_slot=dominant_slot,
        )

    @staticmethod
    def _valid_cue(cue: object) -> Optional[np.ndarray]:
        if cue is None:
            return None
        try:
            arr = np.asarray(cue, dtype=np.float32)
        except Exception:
            return None
        if arr.ndim != 1 or arr.size == 0:
            return None
        if not np.all(np.isfinite(arr)):
            return None
        if float(np.linalg.norm(arr)) <= 1e-8:
            return None
        return np.array(arr, dtype=np.float32, copy=True)

    # ------------------------------------------------------------------
    # Finalization / routing / ASR
    # ------------------------------------------------------------------
    def _recent_context(self) -> Tuple[str, ...]:
        with self._context_lock:
            return tuple(self._recent_transcripts)

    def _remember_transcript(self, text: str) -> None:
        if not text or not self._recent_transcripts.maxlen:
            return
        with self._context_lock:
            self._recent_transcripts.append(text)

    def _remember_overlap_transcripts(self, texts: Sequence[str]) -> None:
        if not self._recent_transcripts.maxlen:
            return
        with self._context_lock:
            for text in texts:
                if not text or text in self._recent_transcripts:
                    continue
                self._recent_transcripts.append(text)

    def _correct_transcript(
        self,
        text: str,
        *,
        speaker_id: str,
        language: str,
        context: Tuple[str, ...],
    ) -> str:
        corrector = self.corrector
        if corrector is None or not text:
            return text
        t0 = time.perf_counter()
        self.metrics.inc("llm_correction_requests")
        try:
            correction_context = CorrectionContext(
                speaker_id=str(speaker_id or ""),
                language=str(language or ""),
                context=tuple(context),
                glossary=self._correction_glossary,
            )
            corrected = corrector.correct(text, correction_context)
            if not isinstance(corrected, str):
                raise TypeError("corrector must return str")
            corrected = corrected.strip()
            if not corrected:
                raise ValueError("corrector returned empty text")
            if len(corrected) > max(64, len(text) * 4 + 64):
                raise ValueError("corrected text is unexpectedly long")
            if corrected != text:
                self.metrics.inc("llm_correction_changed")
            return corrected
        except Exception:
            self.metrics.inc("llm_correction_errors")
            return text
        finally:
            self.metrics.add(
                "llm_correction_seconds", time.perf_counter() - t0
            )

    def _finalize_utterance(
        self,
        utt: _Utterance,
        *,
        speech_end: int,
        end_sample: int,
        reason: str,
        events: List[object],
    ) -> None:
        cfg = self.config
        speech_start = utt.speech_start_sample
        end_sample = int(end_sample)
        if utt.speech_samples < cfg.min_speech_samples:
            self.metrics.inc("utterances_discarded")
            events.append(
                UtteranceDiscardedEvent(
                    utt_id=utt.utt_id,
                    start_sample=utt.start_sample,
                    end_sample=end_sample,
                    reason="too_short",
                )
            )
            return

        overlap, overlap_ratio, dominant_slot = self._diar_summary(
            speech_start, speech_end
        )
        slot = dominant_slot if dominant_slot is not None else 0
        track = self.tracks.get(slot)
        if track is None:
            track = self.tracks.get_or_create(slot, at_sample=speech_start)

        # Supplement evidence for a non-overlapped utterance with no cue yet.
        if (
            not overlap
            and track.embedding is None
            and self.voiceprint is not None
            and speech_end - speech_start >= cfg.evidence_samples
        ):
            try:
                audio = self._clean_ring.get(speech_start, speech_end)
            except IndexError:
                audio = None
            if audio is not None:
                try:
                    embedding = self.voiceprint.extract(audio, cfg.sample_rate)
                    self._record_evidence(slot, embedding)
                except Exception:
                    self.metrics.inc("voiceprint_errors")

        audio_start = max(utt.start_sample, self._clean_ring.earliest_sample)
        audio_end = min(end_sample, self._clean_ring.latest_sample)
        if audio_end <= audio_start:
            audio_start = max(speech_start, self._clean_ring.earliest_sample)
            audio_end = min(speech_end, self._clean_ring.latest_sample)
        if audio_end <= audio_start:
            self.metrics.inc("utterances_discarded")
            events.append(
                UtteranceDiscardedEvent(
                    utt_id=utt.utt_id,
                    start_sample=utt.start_sample,
                    end_sample=end_sample,
                    reason="missing_audio",
                )
            )
            return
        clean_audio = self._clean_ring.get(audio_start, audio_end)

        if not overlap:
            self._finalize_single_speaker(
                utt,
                track=track,
                clean_audio=clean_audio,
                audio_start=audio_start,
                audio_end=audio_end,
                speech_start=speech_start,
                speech_end=speech_end,
                end_sample=end_sample,
                overlap_ratio=overlap_ratio,
                events=events,
            )
            return

        self.metrics.inc("overlap_utterances")
        active_set = self._build_active_speakers(
            speech_start, speech_end, dominant_slot
        )
        job = _OverlapJob(
            utt_id=utt.utt_id,
            clean_audio=np.array(clean_audio, dtype=np.float32, copy=True),
            audio_start=int(audio_start),
            audio_end=int(audio_end),
            start_sample=int(utt.start_sample),
            end_sample=int(end_sample),
            speech_start_sample=int(speech_start),
            speech_end_sample=int(speech_end),
            overlap_ratio=float(overlap_ratio),
            active_set=active_set,
            dominant_slot=dominant_slot,
            recent_context=self._recent_context(),
            deadline=time.monotonic() + cfg.overlap_join_timeout_ms / 1000.0,
        )
        if cfg.bss_async and self._scheduler is not None:
            with self._overlap_cond:
                self._overlap_pending += 1
            # On rejection (queue full / closed) the scheduler invokes
            # _on_overlap_job_dropped synchronously.
            self._scheduler.submit(job)
        else:
            try:
                job_events = self._run_overlap_job(job)
            except Exception:
                job_events = self._discard_events_for_job(
                    job, "all_branches_failed"
                )
            events.extend(job_events)

    def _finalize_single_speaker(
        self,
        utt: _Utterance,
        *,
        track: SpeakerTrack,
        clean_audio: np.ndarray,
        audio_start: int,
        audio_end: int,
        speech_start: int,
        speech_end: int,
        end_sample: int,
        overlap_ratio: float,
        events: List[object],
    ) -> None:
        cfg = self.config
        self.metrics.inc("raw_routes")
        task = self._asr_executor.submit(
            clean_audio, audio_start, audio_end, kind="raw"
        )
        self.metrics.inc("asr_requests_raw")
        outcome = self._asr_executor.wait(task, None)
        if outcome.status == "error" or outcome.result is None:
            if outcome.status == "error":
                self.metrics.inc("asr_failures")
            self.metrics.inc("utterances_discarded")
            events.append(
                UtteranceDiscardedEvent(
                    utt_id=utt.utt_id,
                    start_sample=utt.start_sample,
                    end_sample=end_sample,
                    reason="asr_error",
                )
            )
            return
        asr_res: AsrResult = outcome.result
        raw_text = (asr_res.text or "").strip()
        if not raw_text:
            self.metrics.inc("asr_empty_transcripts")
            self.metrics.inc("utterances_discarded")
            events.append(
                UtteranceDiscardedEvent(
                    utt_id=utt.utt_id,
                    start_sample=utt.start_sample,
                    end_sample=end_sample,
                    reason="empty_transcript",
                )
            )
            return
        text = self._correct_transcript(
            raw_text,
            speaker_id=track.label,
            language=asr_res.language,
            context=self._recent_context(),
        )
        identity_conf = (
            float(track.identity_confidence) if track.speaker_id else 0.0
        )
        speaker_id = track.label
        segment = SpeakerSegment(
            speaker_id=speaker_id,
            text=text,
            confidence=identity_conf,
            source="raw",
            segment_id=f"{utt.utt_id}:{speaker_id}:raw",
            fallback=False,
            route_reason="single_speaker",
            language=asr_res.language,
            emotion=asr_res.emotion,
            events=tuple(asr_res.events),
            start_sample=int(audio_start),
            end_sample=int(audio_end),
        )
        event = TurnFinalEvent(
            utt_id=utt.utt_id,
            start_sample=utt.start_sample,
            end_sample=end_sample,
            speech_start_sample=speech_start,
            speech_end_sample=speech_end,
            speaker_id=speaker_id,
            identity_confidence=identity_conf,
            speaker_slot=int(track.slot),
            track_id=track.track_id,
            overlap=False,
            overlap_ratio=float(overlap_ratio),
            source="raw",
            text=text,
            language=asr_res.language,
            emotion=asr_res.emotion,
            events=tuple(asr_res.events),
            revision=1,
            degraded=False,
            route_reason="single_speaker",
            segments=(segment,),
            uncovered_speakers=(),
            missing_branches=(),
        )
        events.append(event)
        self._remember_transcript(text)
        self.metrics.inc("utterances_finalized")
        if track.speaker_id:
            self.metrics.inc("identities_resolved")
        else:
            self.metrics.inc("identities_unknown")

    # ------------------------------------------------------------------
    # Overlap pipeline: known TSE -> residual -> BSS -> ASR convergence
    # ------------------------------------------------------------------
    def _tse_capability(self) -> TseCapability:
        fn = getattr(self.tse, "capability", None)
        if callable(fn):
            try:
                cap = fn()
                if isinstance(cap, TseCapability) and cap.max_targets >= 1:
                    return cap
            except Exception:
                pass
        return TseCapability()

    def _bss_capability(self) -> BssCapability:
        fn = getattr(self.bss, "capability", None)
        if callable(fn):
            try:
                cap = fn()
                if isinstance(cap, BssCapability) and cap.max_sources >= 1:
                    return cap
            except Exception:
                pass
        return BssCapability()

    def _validate_tse_output(
        self, audio: object, *, expected_len: int
    ) -> Optional[np.ndarray]:
        if audio is None:
            return None
        try:
            arr = np.asarray(audio, dtype=np.float32)
        except Exception:
            return None
        if arr.ndim != 1 or arr.size == 0 or arr.size != expected_len:
            return None
        if not np.all(np.isfinite(arr)):
            return None
        if float(np.linalg.norm(arr)) <= 1e-8:
            return None
        return np.array(arr, dtype=np.float32, copy=True)

    def _validate_bss_source(
        self, src: object, *, expected_len: int
    ) -> Optional[np.ndarray]:
        raw = getattr(src, "audio", src)
        if raw is None:
            return None
        try:
            arr = np.asarray(raw, dtype=np.float32)
        except Exception:
            return None
        if arr.ndim != 1 or arr.size == 0 or arr.size != expected_len:
            return None
        if not np.all(np.isfinite(arr)):
            return None
        if float(np.linalg.norm(arr)) <= 1e-8:
            return None
        return np.array(arr, dtype=np.float32, copy=True)

    def _source_gate(self, audio: np.ndarray) -> bool:
        cfg = self.config
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
            return False
        if rms(arr) < cfg.source_min_rms:
            return False
        active_ms = audio_active_ms(
            arr,
            min_rms=cfg.source_min_rms,
            sample_rate=cfg.sample_rate,
            frame_ms=cfg.frame_ms,
        )
        return active_ms >= cfg.source_min_ms

    def _attribute_bss_source(
        self, audio: np.ndarray, src: object
    ) -> Tuple[Optional[str], float, float]:
        cfg = self.config
        confidence = 0.0
        quality = 0.0
        try:
            raw_conf = float(getattr(src, "confidence", 0.0) or 0.0)
            if np.isfinite(raw_conf):
                confidence = max(0.0, min(1.0, raw_conf))
        except Exception:
            pass
        try:
            raw_quality = float(getattr(src, "quality", 0.0) or 0.0)
            if np.isfinite(raw_quality):
                quality = max(0.0, raw_quality)
        except Exception:
            pass
        if quality <= 0.0:
            quality = confidence

        embedding: Optional[np.ndarray] = None
        raw_embedding = getattr(src, "embedding", None)
        if raw_embedding is not None:
            try:
                cand = np.asarray(raw_embedding, dtype=np.float32)
                if (
                    cand.ndim == 1
                    and cand.size > 0
                    and np.all(np.isfinite(cand))
                    and float(np.linalg.norm(cand)) > 1e-8
                ):
                    embedding = cand
            except Exception:
                embedding = None
        if embedding is None and self.voiceprint is not None:
            try:
                cand = np.asarray(
                    self.voiceprint.extract(audio.copy(), cfg.sample_rate),
                    dtype=np.float32,
                )
                if (
                    cand.ndim == 1
                    and cand.size > 0
                    and np.all(np.isfinite(cand))
                    and float(np.linalg.norm(cand)) > 1e-8
                ):
                    embedding = cand
            except Exception:
                self.metrics.inc("voiceprint_errors")
                embedding = None

        matched_id: Optional[str] = None
        matched_conf = 0.0
        if embedding is not None and self.registry is not None:
            try:
                ident = self.registry.identify(embedding)
                if ident.matched and ident.speaker_id:
                    matched_id = ident.speaker_id
                    matched_conf = float(ident.score)
            except Exception:
                self.metrics.inc("voiceprint_errors")
        return matched_id, matched_conf, quality

    def _await_overlap_asr(
        self,
        task: AsrTask,
        deadline: float,
        *,
        speaker_id: str,
        context: Tuple[str, ...],
    ) -> Tuple[str, Optional[AsrResult], str]:
        cfg = self.config
        remaining_before = max(0.0, deadline - time.monotonic())
        task_timeout_s = cfg.asr_task_timeout_ms / 1000.0
        wait_s = min(task_timeout_s, remaining_before)
        deadline_bounded = remaining_before <= task_timeout_s + 1e-9
        outcome = self._asr_executor.wait(task, wait_s)
        if outcome.status == "ok":
            res = outcome.result
            if res is None:
                self.metrics.inc("asr_empty_transcripts")
                return "empty", None, ""
            text = (res.text or "").strip()
            if not text:
                self.metrics.inc("asr_empty_transcripts")
                return "empty", res, ""
            corrected = self._correct_transcript(
                text,
                speaker_id=speaker_id,
                language=res.language,
                context=context,
            )
            return "ok", res, corrected
        if outcome.status == "timeout":
            self.metrics.inc("asr_timeouts")
            self.metrics.inc("overlap_branch_timeouts")
            if deadline_bounded or time.monotonic() >= deadline - 1e-6:
                return "timeout_deadline", None, ""
            return "timeout", None, ""
        if outcome.status == "error":
            self.metrics.inc("asr_failures")
            return "error", None, ""
        return "cancelled", None, ""

    @staticmethod
    def _ordered_missing(missing: Set[str]) -> Tuple[str, ...]:
        return tuple(name for name in ("tse", "bss", "asr") if name in missing)

    @staticmethod
    def _primary_ref(active: ActiveSpeakerSet) -> Optional[SpeakerRef]:
        refs = list(active.speakers)
        for ref in refs:
            if ref.is_dominant:
                return ref
        return refs[0] if refs else None

    def _dominant_label(self, job: _OverlapJob) -> str:
        slot = job.dominant_slot if job.dominant_slot is not None else 0
        track = self.tracks.get(slot)
        if track is not None:
            return track.label
        return f"unknown_{int(slot) + 1}"

    def _speaker_known(self, speaker_id: str) -> bool:
        if self.registry is None:
            return False
        try:
            return speaker_id in self.registry
        except Exception:
            return False

    def _run_overlap_job(self, job: _OverlapJob) -> List[object]:
        cfg = self.config
        sr = cfg.sample_rate
        clean = job.clean_audio
        clean_rms = rms(clean)
        active = job.active_set
        refs = list(active.speakers)
        deadline = job.deadline
        missing: Set[str] = set()
        degraded_branch = False
        join_timeout = False

        def remaining() -> float:
            return max(0.0, deadline - time.monotonic())

        def add_missing(name: str) -> None:
            missing.add(name)

        known_refs = [
            ref
            for ref in refs
            if ref.voiceprint_confirmed and ref.speaker_id
        ]
        known_with_cue = [ref for ref in known_refs if ref.cue is not None]
        known_no_cue = [ref for ref in known_refs if ref.cue is None]
        for _ in known_no_cue:
            self.metrics.inc("tse_targets_skipped_no_cue")

        tse_target_results: List[Tuple[str, TseTargetResult]] = []

        # ---- Stage 1: per-known-speaker TSE (serial) ----------------------
        tse_candidates: List[_TseCandidate] = []
        tse_submitted_ids: Set[str] = set()
        tse_submitted_count = 0
        for ref in known_no_cue:
            tse_target_results.append(
                (
                    ref.key,
                    TseTargetResult(speaker_key=ref.key, error="no_cue"),
                )
            )
        if cfg.tse_enabled and self.tse is not None:
            cap = self._tse_capability()
            effective_max = min(cfg.tse_max_targets, max(1, cap.max_targets))
            planned = known_with_cue[:effective_max]
            not_planned = known_with_cue[effective_max:]
            if not_planned:
                add_missing("tse")
                degraded_branch = True
                for ref in not_planned:
                    tse_target_results.append(
                        (
                            ref.key,
                            TseTargetResult(
                                speaker_key=ref.key, error="not_requested"
                            ),
                        )
                    )
            for ref in planned:
                if remaining() <= 0.0:
                    join_timeout = True
                    add_missing("tse")
                    degraded_branch = True
                    tse_target_results.append(
                        (
                            ref.key,
                            TseTargetResult(
                                speaker_key=ref.key, error="timeout"
                            ),
                        )
                    )
                    continue
                self.metrics.inc("tse_targets_requested")
                timeout_s = min(
                    cfg.tse_target_timeout_ms / 1000.0, remaining()
                )

                def _on_late() -> None:
                    self.metrics.inc("late_branch_results_dropped")

                try:
                    raw = call_with_timeout(
                        lambda ref=ref: self.tse.extract(
                            clean.copy(), ref.cue.copy(), sr
                        ),
                        timeout_s,
                        on_late=_on_late,
                    )
                except Exception:
                    self.metrics.inc("tse_target_failures")
                    self.metrics.inc("tse_errors")
                    add_missing("tse")
                    degraded_branch = True
                    tse_target_results.append(
                        (
                            ref.key,
                            TseTargetResult(speaker_key=ref.key, error="failed"),
                        )
                    )
                    continue
                if raw is TIMEOUT:
                    self.metrics.inc("tse_target_failures")
                    self.metrics.inc("overlap_branch_timeouts")
                    add_missing("tse")
                    degraded_branch = True
                    if remaining() <= 1e-6:
                        join_timeout = True
                    tse_target_results.append(
                        (
                            ref.key,
                            TseTargetResult(speaker_key=ref.key, error="timeout"),
                        )
                    )
                    continue

                if isinstance(raw, TseTargetResult):
                    score = 1.0
                    try:
                        score = float(raw.score)
                    except Exception:
                        score = 0.0
                    if not np.isfinite(score):
                        score = 0.0
                    if raw.error is not None:
                        result = TseTargetResult(
                            speaker_key=ref.key,
                            audio=raw.audio,
                            score=score,
                            cancel_gain=raw.cancel_gain,
                            error=str(raw.error),
                        )
                    else:
                        audio = self._validate_tse_output(
                            raw.audio, expected_len=clean.size
                        )
                        if audio is None:
                            result = TseTargetResult(
                                speaker_key=ref.key,
                                score=score,
                                cancel_gain=raw.cancel_gain,
                                error="invalid",
                            )
                        else:
                            result = TseTargetResult(
                                speaker_key=ref.key,
                                audio=audio,
                                score=score,
                                cancel_gain=raw.cancel_gain,
                                error=None,
                            )
                else:
                    audio = self._validate_tse_output(
                        raw, expected_len=clean.size
                    )
                    if audio is None:
                        result = TseTargetResult(
                            speaker_key=ref.key, error="invalid"
                        )
                    else:
                        result = TseTargetResult(
                            speaker_key=ref.key,
                            audio=audio,
                            score=1.0,
                            cancel_gain=None,
                            error=None,
                        )

                if result.error is not None:
                    self.metrics.inc("tse_target_failures")
                    add_missing("tse")
                    degraded_branch = True
                    tse_target_results.append((ref.key, result))
                    continue

                self.metrics.inc("tse_targets_succeeded")
                if float(result.score) < cfg.tse_residual_min_score:
                    self.metrics.inc("tse_quality_rejected")
                assert result.audio is not None
                tse_target_results.append((ref.key, result))
                if not self._source_gate(result.audio):
                    self.metrics.inc("source_gated")
                    continue
                task = self._asr_executor.submit(
                    result.audio,
                    job.audio_start,
                    job.audio_end,
                    kind="tse",
                )
                self.metrics.inc("asr_requests_tse")
                self.metrics.inc("tse_outputs_submitted_to_asr")
                tse_candidates.append(_TseCandidate(ref=ref, task=task))
                tse_submitted_ids.add(str(ref.speaker_id))
                tse_submitted_count += 1
        else:
            if known_with_cue:
                add_missing("tse")
                degraded_branch = True
                for ref in known_with_cue:
                    tse_target_results.append(
                        (
                            ref.key,
                            TseTargetResult(
                                speaker_key=ref.key, error="tse_disabled"
                            ),
                        )
                    )

        # ---- Stage 2: residual construction -------------------------------
        residual_result = self._residual_builder.build(
            clean, tse_target_results
        )
        if residual_result.canceled_keys:
            self.metrics.inc(
                "tse_residual_targets_subtracted",
                len(residual_result.canceled_keys),
            )
        if residual_result.skipped_keys:
            self.metrics.inc(
                "tse_residual_cancel_skipped",
                len(residual_result.skipped_keys),
            )
        self.metrics.set("residual_rms", float(residual_result.rms))
        self.metrics.set(
            "residual_energy_ratio",
            float(residual_result.rms / clean_rms)
            if clean_rms > 1e-12
            else 0.0,
        )

        # ---- Stage 3: residual-only BSS -----------------------------------
        bss_candidates: List[_BssCandidate] = []
        bss_submitted_count = 0
        if residual_result.valid:
            needed_bss = max(
                0, active.detected - len(tse_submitted_ids)
            )
            if cfg.bss_enabled and self.bss is not None:
                if remaining() <= 0.0:
                    join_timeout = True
                    if needed_bss > 0:
                        add_missing("bss")
                        degraded_branch = True
                else:
                    cap = self._bss_capability()
                    remaining_budget = max(
                        1,
                        cfg.overlap_max_speakers - len(tse_submitted_ids),
                    )
                    requested = min(
                        cfg.bss_max_sources,
                        max(1, cap.max_sources),
                        remaining_budget,
                    )
                    self.metrics.inc("bss_jobs")
                    self.metrics.inc("bss_input_is_residual")

                    def _on_bss_late() -> None:
                        self.metrics.inc("late_branch_results_dropped")

                    timeout_s = remaining()
                    try:
                        raw_sources = call_with_timeout(
                            lambda: self.bss.separate(
                                residual_result.residual.copy(),
                                sample_rate=sr,
                                max_sources=requested,
                            ),
                            timeout_s,
                            on_late=_on_bss_late,
                        )
                    except Exception:
                        self.metrics.inc("bss_failed_jobs")
                        add_missing("bss")
                        degraded_branch = True
                        raw_sources = []
                    else:
                        if raw_sources is TIMEOUT:
                            self.metrics.inc("bss_failed_jobs")
                            self.metrics.inc("overlap_branch_timeouts")
                            add_missing("bss")
                            degraded_branch = True
                            if remaining() <= 1e-6:
                                join_timeout = True
                            raw_sources = []
                    if isinstance(raw_sources, (BssSource, np.ndarray)):
                        source_list = [raw_sources]
                    else:
                        try:
                            source_list = list(raw_sources or [])
                        except TypeError:
                            source_list = []
                    source_list = source_list[:requested]
                    self.metrics.inc("bss_sources_returned", len(source_list))
                    for idx, src in enumerate(source_list):
                        audio = self._validate_bss_source(
                            src, expected_len=clean.size
                        )
                        if audio is None:
                            self.metrics.inc("bss_source_failures")
                            continue
                        if not self._source_gate(audio):
                            self.metrics.inc("source_gated")
                            continue
                        matched_id, matched_conf, quality = (
                            self._attribute_bss_source(audio, src)
                        )
                        task = self._asr_executor.submit(
                            audio,
                            job.audio_start,
                            job.audio_end,
                            kind="bss",
                        )
                        self.metrics.inc("asr_requests_bss")
                        source_id = str(
                            getattr(src, "source_id", "") or f"bss-{idx}"
                        )
                        bss_candidates.append(
                            _BssCandidate(
                                index=idx + 1,
                                source_id=source_id,
                                matched_speaker_id=matched_id,
                                confidence=matched_conf,
                                quality=quality,
                                task=task,
                            )
                        )
                        bss_submitted_count += 1
                    if (
                        bss_submitted_count + len(tse_submitted_ids)
                        < active.detected
                    ):
                        add_missing("bss")
                        degraded_branch = True
            else:
                if needed_bss > 0:
                    add_missing("bss")
                    degraded_branch = True
        else:
            self.metrics.inc("residual_empty")
            self.metrics.inc("bss_skipped_residual_empty")

        # ---- Stage 4: RAW fallback only when no separated candidate ------
        raw_candidate: Optional[_RawCandidate] = None
        raw_fallback_used = False
        if not tse_candidates and not bss_candidates:
            raw_fallback_used = True
            self.metrics.inc("raw_fallbacks")
            self.metrics.inc("raw_routes")
            raw_task = self._asr_executor.submit(
                clean, job.audio_start, job.audio_end, kind="raw"
            )
            self.metrics.inc("asr_requests_raw")
            raw_candidate = _RawCandidate(task=raw_task)

        # ---- Stage 5: converge all branch ASR tasks -----------------------
        candidate_segments: List[SpeakerSegment] = []
        tse_segment_speakers: Set[str] = set()

        for cand in tse_candidates:
            ref = cand.ref
            sid = str(ref.speaker_id or ref.display_id)
            status, res, text = self._await_overlap_asr(
                cand.task,
                deadline,
                speaker_id=sid,
                context=job.recent_context,
            )
            if status in ("error", "timeout", "timeout_deadline"):
                add_missing("asr")
                degraded_branch = True
                if status == "timeout_deadline":
                    join_timeout = True
            if status != "ok" or not text or res is None:
                continue
            if sid in tse_segment_speakers:
                continue
            tse_segment_speakers.add(sid)
            candidate_segments.append(
                SpeakerSegment(
                    speaker_id=sid,
                    text=text,
                    confidence=float(ref.identity_confidence),
                    source="tse",
                    segment_id=f"{job.utt_id}:{sid}:tse",
                    fallback=False,
                    route_reason=f"overlap_tse_{ref.cue_source}",
                    language=res.language,
                    emotion=res.emotion,
                    events=tuple(res.events),
                    start_sample=int(job.audio_start),
                    end_sample=int(job.audio_end),
                )
            )

        bss_results: List[
            Tuple[_BssCandidate, str, str, Optional[AsrResult], str]
        ] = []
        for cand in bss_candidates:
            if cand.matched_speaker_id:
                sid = cand.matched_speaker_id
            else:
                sid = f"unknown_bss_{cand.index}"
            status, res, text = self._await_overlap_asr(
                cand.task,
                deadline,
                speaker_id=sid,
                context=job.recent_context,
            )
            if status in ("error", "timeout", "timeout_deadline"):
                add_missing("asr")
                degraded_branch = True
                if status == "timeout_deadline":
                    join_timeout = True
            bss_results.append(
                (
                    cand,
                    sid,
                    status,
                    res,
                    text if status == "ok" and text else "",
                )
            )

        known_groups: Dict[str, List[Tuple[_BssCandidate, str, AsrResult, str]]] = {}
        unknown_groups: List[Tuple[_BssCandidate, AsrResult, str]] = []
        for cand, sid, status, res, text in bss_results:
            if cand.matched_speaker_id and cand.matched_speaker_id in tse_segment_speakers:
                self.metrics.inc("bss_known_leakage")
                continue
            if cand.matched_speaker_id:
                if res is not None:
                    known_groups.setdefault(cand.matched_speaker_id, []).append(
                        (cand, status, res, text)
                    )
                else:
                    known_groups.setdefault(cand.matched_speaker_id, [])
            else:
                if status == "ok" and text and res is not None:
                    unknown_groups.append((cand, res, text))

        for sid, group in known_groups.items():
            ordered = sorted(
                group,
                key=lambda item: (
                    -float(item[0].confidence),
                    -float(item[0].quality),
                    int(item[0].index),
                ),
            )
            chosen = None
            for item in ordered:
                if item[1] == "ok" and item[3]:
                    chosen = item
                    break
            if chosen is None:
                # No ASR text: all sources still hit the same speaker.
                if len(group) > 1:
                    self.metrics.inc(
                        "bss_duplicate_speakers", len(group) - 1
                    )
                continue
            chosen_cand, _, chosen_res, chosen_text = chosen
            for item in group:
                if item[0] is not chosen_cand:
                    self.metrics.inc("bss_duplicate_speakers")
            self.metrics.inc("bss_recovered_known")
            candidate_segments.append(
                SpeakerSegment(
                    speaker_id=sid,
                    text=chosen_text,
                    confidence=float(chosen_cand.confidence),
                    source="bss",
                    segment_id=f"{job.utt_id}:{sid}:bss",
                    fallback=True,
                    route_reason="bss_residual_recovery",
                    language=chosen_res.language,
                    emotion=chosen_res.emotion,
                    events=tuple(chosen_res.events),
                    start_sample=int(job.audio_start),
                    end_sample=int(job.audio_end),
                )
            )

        unknown_groups.sort(key=lambda item: item[0].index)
        for cand, res, text in unknown_groups:
            sid = f"unknown_bss_{cand.index}"
            candidate_segments.append(
                SpeakerSegment(
                    speaker_id=sid,
                    text=text,
                    confidence=0.0,
                    source="bss",
                    segment_id=f"{job.utt_id}:{sid}:bss",
                    fallback=False,
                    route_reason="bss_residual_unknown",
                    language=res.language,
                    emotion=res.emotion,
                    events=tuple(res.events),
                    start_sample=int(job.audio_start),
                    end_sample=int(job.audio_end),
                )
            )

        primary_ref = self._primary_ref(active)
        if raw_candidate is not None:
            if primary_ref is not None:
                raw_sid = primary_ref.display_id
                raw_conf = (
                    float(primary_ref.identity_confidence)
                    if primary_ref.voiceprint_confirmed
                    else 0.0
                )
            else:
                raw_sid = self._dominant_label(job)
                raw_conf = 0.0
            status, res, text = self._await_overlap_asr(
                raw_candidate.task,
                deadline,
                speaker_id=raw_sid,
                context=job.recent_context,
            )
            if status in ("error", "timeout", "timeout_deadline"):
                add_missing("asr")
                degraded_branch = True
                if status == "timeout_deadline":
                    join_timeout = True
            if status == "ok" and text and res is not None:
                candidate_segments.append(
                    SpeakerSegment(
                        speaker_id=raw_sid,
                        text=text,
                        confidence=raw_conf,
                        source="raw",
                        segment_id=f"{job.utt_id}:{raw_sid}:raw",
                        fallback=True,
                        route_reason="raw_fallback",
                        language=res.language,
                        emotion=res.emotion,
                        events=tuple(res.events),
                        start_sample=int(job.audio_start),
                        end_sample=int(job.audio_end),
                    )
                )

        # ---- Stage 6: coverage mapping and deterministic segment order ----
        ref_by_speaker: Dict[str, SpeakerRef] = {
            ref.speaker_id: ref
            for ref in refs
            if ref.voiceprint_confirmed and ref.speaker_id
        }
        seg_slot: Dict[str, int] = {}
        covered_slots: Set[int] = set()
        for seg in candidate_segments:
            if seg.source == "tse":
                ref = ref_by_speaker.get(seg.speaker_id)
                if ref is not None:
                    seg_slot[seg.segment_id] = ref.slot
                    covered_slots.add(ref.slot)
            elif seg.source == "bss" and seg.speaker_id in ref_by_speaker:
                ref = ref_by_speaker[seg.speaker_id]
                seg_slot[seg.segment_id] = ref.slot
                covered_slots.add(ref.slot)
        remaining_refs = [
            ref for ref in refs if ref.slot not in covered_slots
        ]
        for seg in candidate_segments:
            if seg.source == "bss" and seg.segment_id not in seg_slot:
                if remaining_refs:
                    ref = remaining_refs.pop(0)
                    seg_slot[seg.segment_id] = ref.slot
                    covered_slots.add(ref.slot)
        for seg in candidate_segments:
            if seg.source == "raw":
                ref = primary_ref
                if ref is not None:
                    seg_slot[seg.segment_id] = ref.slot
                    covered_slots.add(ref.slot)

        def _segment_sort_key(seg: SpeakerSegment) -> Tuple:
            priority = {"tse": 0, "bss": 1, "raw": 2}.get(seg.source, 3)
            if seg.speaker_id.startswith("unknown_bss_"):
                suffix = seg.speaker_id.rsplit("_", 1)[-1]
                idx = int(suffix) if suffix.isdigit() else 10**6
                return (1, idx, priority, seg.segment_id)
            slot = seg_slot.get(seg.segment_id)
            return (
                0,
                int(slot) if slot is not None else 10**6,
                priority,
                seg.speaker_id,
            )

        segments = sorted(candidate_segments, key=_segment_sort_key)
        uncovered, covered_count, coverage_ratio = self._record_overlap_coverage(
            active, segments, seg_slot
        )
        missing_tuple = self._ordered_missing(missing)
        if not segments:
            reason_discard = (
                "overlap_join_timeout" if join_timeout else "all_branches_failed"
            )
            self.metrics.inc("utterances_discarded")
            return [
                UtteranceDiscardedEvent(
                    utt_id=job.utt_id,
                    start_sample=job.start_sample,
                    end_sample=job.end_sample,
                    reason=reason_discard,
                )
            ]

        degraded = bool(
            degraded_branch
            or join_timeout
            or missing_tuple
            or uncovered
            or raw_fallback_used
        )
        primary = segments[0]
        has_tse = any(seg.source == "tse" for seg in segments)
        has_bss = any(seg.source == "bss" for seg in segments)
        has_raw = any(seg.source == "raw" for seg in segments)
        if join_timeout:
            top_source = primary.source if len(segments) == 1 else "mixed"
            top_route_reason = "overlap_join_timeout"
        elif len(segments) == 1:
            top_source = primary.source
            top_route_reason = primary.route_reason
        else:
            top_source = "mixed"
            if has_tse and has_bss:
                top_route_reason = "overlap_tse_residual_bss"
            elif has_tse:
                top_route_reason = "overlap_tse"
            elif has_bss:
                top_route_reason = "overlap_residual_bss"
            elif has_raw:
                top_route_reason = "raw_fallback"
            else:
                top_route_reason = primary.route_reason

        speaker_slot: Optional[int] = None
        track_id: Optional[str] = None
        if primary.source == "tse":
            ref = ref_by_speaker.get(primary.speaker_id)
            if ref is not None:
                speaker_slot = ref.slot
                track_id = ref.track_id
        elif primary.source == "bss":
            ref = ref_by_speaker.get(primary.speaker_id)
            if ref is not None:
                speaker_slot = ref.slot
                track_id = ref.track_id
            else:
                slot = seg_slot.get(primary.segment_id)
                speaker_slot = slot
                if slot is not None:
                    track = self.tracks.get(slot)
                    track_id = track.track_id if track is not None else None
        else:
            slot = seg_slot.get(primary.segment_id)
            speaker_slot = slot
            if primary_ref is not None and (
                slot is None or primary_ref.slot == slot
            ):
                speaker_slot = primary_ref.slot
                track_id = primary_ref.track_id
            elif slot is not None:
                track = self.tracks.get(slot)
                track_id = track.track_id if track is not None else None

        event = TurnFinalEvent(
            utt_id=job.utt_id,
            start_sample=job.start_sample,
            end_sample=job.end_sample,
            speech_start_sample=job.speech_start_sample,
            speech_end_sample=job.speech_end_sample,
            speaker_id=primary.speaker_id,
            overlap=True,
            source=top_source,
            text=primary.text,
            identity_confidence=float(primary.confidence),
            speaker_slot=speaker_slot,
            track_id=track_id,
            overlap_ratio=float(job.overlap_ratio),
            language=primary.language,
            emotion=primary.emotion,
            events=tuple(primary.events),
            revision=1,
            degraded=degraded,
            route_reason=top_route_reason,
            segments=tuple(segments),
            uncovered_speakers=uncovered,
            missing_branches=missing_tuple,
        )
        tse_segment_count = sum(1 for seg in segments if seg.source == "tse")
        bss_segment_count = sum(1 for seg in segments if seg.source == "bss")
        if tse_segment_count:
            self.metrics.inc("tse_routes", tse_segment_count)
        if bss_segment_count:
            self.metrics.inc("bss_routes", bss_segment_count)
        for seg in segments:
            if self._speaker_known(seg.speaker_id):
                self.metrics.inc("identities_resolved")
            else:
                self.metrics.inc("identities_unknown")
        self._remember_overlap_transcripts([seg.text for seg in segments])
        self.metrics.inc("utterances_finalized")
        return [event]

    def _record_overlap_coverage(
        self,
        active: ActiveSpeakerSet,
        segments: Sequence[SpeakerSegment],
        seg_slot: Dict[str, int],
    ) -> Tuple[Tuple[str, ...], int, float]:
        refs = list(active.speakers)
        covered_slots = set(seg_slot.values())
        uncovered_list = [
            ref.display_id for ref in refs if ref.slot not in covered_slots
        ]
        uncovered = tuple(dict.fromkeys(uncovered_list))
        covered_count = sum(1 for ref in refs if ref.slot in covered_slots)
        detected = int(active.detected)
        if detected > 0:
            ratio = float(covered_count) / float(detected)
        else:
            ratio = 1.0 if segments else 0.0
        self.metrics.inc("overlap_speakers_detected", detected)
        self.metrics.inc("overlap_speakers_known", active.known_count)
        self.metrics.inc("overlap_speakers_covered", covered_count)
        self.metrics.inc("uncovered_speakers", len(uncovered))
        self.metrics.set("coverage_ratio", ratio)
        self.metrics.inc("overlap_segments_emitted", len(segments))
        return uncovered, covered_count, ratio

    def _discard_events_for_job(
        self, job: _OverlapJob, reason: str
    ) -> List[object]:
        self.metrics.inc("utterances_discarded")
        self._record_overlap_coverage(job.active_set, [], {})
        return [
            UtteranceDiscardedEvent(
                utt_id=job.utt_id,
                start_sample=job.start_sample,
                end_sample=job.end_sample,
                reason=reason,
            )
        ]

    def _record_dropped_discard_coverage(self, job: _OverlapJob) -> None:
        self._record_overlap_coverage(job.active_set, [], {})

    # ------------------------------------------------------------------
    # Async overlap scheduling / dropped branch fallback
    # ------------------------------------------------------------------
    def _finish_overlap_pending(self) -> None:
        with self._overlap_cond:
            self._overlap_pending = max(0, self._overlap_pending - 1)
            self._overlap_cond.notify_all()

    def _overlap_worker(self, job: _OverlapJob) -> None:
        try:
            events = self._run_overlap_job(job)
        except Exception:
            events = self._discard_events_for_job(
                job, "all_branches_failed"
            )
        with self._overlap_cond:
            closing = self._closing_no_wait or self._closed
            if not closing:
                self._overlap_results.append(events)
            self._overlap_pending = max(0, self._overlap_pending - 1)
            self._overlap_cond.notify_all()

    def _drain_overlap_results(self) -> List[object]:
        events: List[object] = []
        with self._overlap_cond:
            while self._overlap_results:
                events.extend(self._overlap_results.popleft())
        return events

    def _on_overlap_job_dropped(self, job: _OverlapJob) -> None:
        self.metrics.inc("branch_dropped_jobs")
        self.metrics.inc("bss_dropped_jobs")
        with self._overlap_cond:
            closing = self._closing_no_wait or self._closed
        if closing:
            self._finish_overlap_pending()
            return
        try:
            task = self._asr_executor.submit(
                job.clean_audio,
                job.audio_start,
                job.audio_end,
                kind="raw",
            )
        except Exception:
            self._finish_overlap_pending()
            with self._overlap_cond:
                if not (self._closing_no_wait or self._closed):
                    self._overlap_results.append(
                        self._discard_events_for_job(
                            job, "all_branches_failed"
                        )
                    )
                    self._overlap_cond.notify_all()
            return
        self.metrics.inc("raw_fallbacks")
        self.metrics.inc("raw_routes")
        self.metrics.inc("asr_requests_raw")
        record = _DroppedOverlap(
            job=job, task=task, deadline=job.deadline
        )
        with self._overlap_cond:
            self._dropped_jobs.append(record)

    def _build_dropped_overlap_event(
        self,
        rec: _DroppedOverlap,
        res: AsrResult,
        raw_text: str,
    ) -> TurnFinalEvent:
        cfg = self.config
        job = rec.job
        active = job.active_set
        primary_ref = self._primary_ref(active)
        if primary_ref is not None:
            speaker_id = primary_ref.display_id
            confidence = (
                float(primary_ref.identity_confidence)
                if primary_ref.voiceprint_confirmed
                else 0.0
            )
            speaker_slot = primary_ref.slot
            track_id = primary_ref.track_id
        else:
            speaker_id = self._dominant_label(job)
            confidence = 0.0
            speaker_slot = (
                job.dominant_slot if job.dominant_slot is not None else 0
            )
            track = self.tracks.get(speaker_slot)
            track_id = track.track_id if track is not None else None
        text = self._correct_transcript(
            raw_text,
            speaker_id=speaker_id,
            language=res.language,
            context=job.recent_context,
        )
        segment = SpeakerSegment(
            speaker_id=speaker_id,
            text=text,
            confidence=confidence,
            source="raw",
            segment_id=f"{job.utt_id}:{speaker_id}:raw",
            fallback=True,
            route_reason="overlap_branch_dropped",
            language=res.language,
            emotion=res.emotion,
            events=tuple(res.events),
            start_sample=int(job.audio_start),
            end_sample=int(job.audio_end),
        )
        seg_slot: Dict[str, int] = {}
        if primary_ref is not None:
            seg_slot[segment.segment_id] = primary_ref.slot
        uncovered, _, _ = self._record_overlap_coverage(
            active, [segment], seg_slot
        )
        missing: Set[str] = set()
        if (
            cfg.tse_enabled
            and self.tse is not None
            and any(
                ref.voiceprint_confirmed and ref.cue is not None
                for ref in active.speakers
            )
        ):
            missing.add("tse")
        if cfg.bss_enabled and self.bss is not None:
            missing.add("bss")
        missing_tuple = self._ordered_missing(missing)
        event = TurnFinalEvent(
            utt_id=job.utt_id,
            start_sample=job.start_sample,
            end_sample=job.end_sample,
            speech_start_sample=job.speech_start_sample,
            speech_end_sample=job.speech_end_sample,
            speaker_id=speaker_id,
            overlap=True,
            source="raw",
            text=text,
            identity_confidence=confidence,
            speaker_slot=speaker_slot,
            track_id=track_id,
            overlap_ratio=float(job.overlap_ratio),
            language=res.language,
            emotion=res.emotion,
            events=tuple(res.events),
            revision=1,
            degraded=True,
            route_reason="overlap_branch_dropped",
            segments=(segment,),
            uncovered_speakers=uncovered,
            missing_branches=missing_tuple,
        )
        if self._speaker_known(speaker_id):
            self.metrics.inc("identities_resolved")
        else:
            self.metrics.inc("identities_unknown")
        self._remember_overlap_transcripts([text])
        self.metrics.inc("utterances_finalized")
        return event

    def _poll_dropped_jobs(self) -> List[object]:
        events: List[object] = []
        with self._overlap_cond:
            records = list(self._dropped_jobs)
            self._dropped_jobs.clear()
        keep: List[_DroppedOverlap] = []
        for rec in records:
            task = rec.task
            with task._lock:
                done = task.done.is_set()
            if done:
                outcome = self._asr_executor.wait(task, 0.0)
                if outcome.status == "cancelled":
                    self._finish_overlap_pending()
                    continue
                if outcome.status == "error" or outcome.result is None:
                    if outcome.status == "error":
                        self.metrics.inc("asr_failures")
                    self.metrics.inc("utterances_discarded")
                    self._record_dropped_discard_coverage(rec.job)
                    events.append(
                        UtteranceDiscardedEvent(
                            utt_id=rec.job.utt_id,
                            start_sample=rec.job.start_sample,
                            end_sample=rec.job.end_sample,
                            reason="all_branches_failed",
                        )
                    )
                    self._finish_overlap_pending()
                    continue
                res: AsrResult = outcome.result
                raw_text = (res.text or "").strip()
                if not raw_text:
                    self.metrics.inc("asr_empty_transcripts")
                    self.metrics.inc("utterances_discarded")
                    self._record_dropped_discard_coverage(rec.job)
                    events.append(
                        UtteranceDiscardedEvent(
                            utt_id=rec.job.utt_id,
                            start_sample=rec.job.start_sample,
                            end_sample=rec.job.end_sample,
                            reason="all_branches_failed",
                        )
                    )
                    self._finish_overlap_pending()
                    continue
                events.append(
                    self._build_dropped_overlap_event(rec, res, raw_text)
                )
                self._finish_overlap_pending()
                continue
            if time.monotonic() >= rec.deadline:
                outcome = self._asr_executor.wait(task, 0.0)
                if outcome.status == "ok" and outcome.result is not None:
                    res = outcome.result
                    raw_text = (res.text or "").strip()
                    if raw_text:
                        events.append(
                            self._build_dropped_overlap_event(
                                rec, res, raw_text
                            )
                        )
                    else:
                        self.metrics.inc("asr_empty_transcripts")
                        self.metrics.inc("utterances_discarded")
                        self._record_dropped_discard_coverage(rec.job)
                        events.append(
                            UtteranceDiscardedEvent(
                                utt_id=rec.job.utt_id,
                                start_sample=rec.job.start_sample,
                                end_sample=rec.job.end_sample,
                                reason="overlap_join_timeout",
                            )
                        )
                    self._finish_overlap_pending()
                    continue
                if outcome.status == "error":
                    self.metrics.inc("asr_failures")
                self.metrics.inc("overlap_branch_timeouts")
                self.metrics.inc("utterances_discarded")
                self._record_dropped_discard_coverage(rec.job)
                events.append(
                    UtteranceDiscardedEvent(
                        utt_id=rec.job.utt_id,
                        start_sample=rec.job.start_sample,
                        end_sample=rec.job.end_sample,
                        reason="overlap_join_timeout",
                    )
                )
                self._finish_overlap_pending()
                continue
            keep.append(rec)
        if keep:
            with self._overlap_cond:
                self._dropped_jobs = keep + self._dropped_jobs
        return events

    # ------------------------------------------------------------------
    # Housekeeping
    # ------------------------------------------------------------------
    def _prune(self, now_sample: int) -> None:
        cfg = self.config
        echo_cutoff = now_sample - cfg.ring_samples
        if len(self._echo_risk) > 0:
            for key in [k for k in self._echo_risk if k < echo_cutoff]:
                self._echo_risk.pop(key, None)
                self._frame_tts.pop(key, None)
        diar_cutoff = now_sample - cfg.diar_history_s * cfg.sample_rate
        if len(self._diar_history) > 0:
            for key in [k for k in self._diar_history if k < diar_cutoff]:
                self._diar_history.pop(key, None)


__all__ = ["VoiceInputEngine"]
