"""Streaming single-microphone multi-speaker voice input engine."""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from ..audio import AudioRingBuffer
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
    BargeInCandidateEvent,
    BssJobResult,
    CorrectionContext,
    DiarizationResult,
    IdentificationResult,
    SpeakerSegment,
    SpeechStartedEvent,
    TurnFinalEvent,
    UtteranceDiscardedEvent,
    VadFrame,
)
from .arbiter import ResultArbiter
from .floor import FloorManager
from .metrics import Metrics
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
class _BssJob:
    utt_id: str
    audio: np.ndarray
    start_sample: int
    end_sample: int
    context: Tuple[str, ...] = ()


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
        floor: Optional[FloorManager] = None,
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
            dict.fromkeys((*cfg.llm_glossary, *cfg.wake_words))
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
        self.floor = floor or FloorManager.from_config(cfg)
        self.metrics = metrics or Metrics()
        self.arbiter = ResultArbiter()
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

        # Async BSS
        self._bss_queue: Optional[queue.Queue] = None
        if cfg.bss_enabled and bss is not None:
            self._bss_queue = queue.Queue(maxsize=cfg.bss_queue_size)
        self._bss_results: "queue.Queue[BssJobResult]" = queue.Queue()
        self._bss_worker: Optional[threading.Thread] = None
        self._bss_cond = threading.Condition()
        self._bss_pending = 0

        self._closed = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    @property
    def next_sample(self) -> int:
        return self._next_sample

    @property
    def pending_bss_jobs(self) -> int:
        with self._bss_cond:
            return self._bss_pending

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
            self.floor.refresh(self._next_sample)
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
        assert chunk_start == (self._clean_ring.latest_sample if self._clean_ring.total_samples else 0)

        # TTS state transitions and echo tail gating.
        prev_tts = self._tts_active
        if prev_tts and not tts:
            self._echo_hold_until = max(
                self._echo_hold_until, chunk_start + cfg.echo_tail_samples
            )
            self.floor.refresh(chunk_start)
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

        # ---- Async BSS results --------------------------------------------
        events.extend(self._drain_bss_results())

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
        with self._bss_cond:
            while self._bss_pending > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._bss_cond.wait(remaining)
        return self._drain_bss_results()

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
            end_sample = min(
                speech_end + cfg.post_roll_samples, self._next_sample
            )
            self._finalize_utterance(
                utt,
                speech_end=speech_end,
                end_sample=end_sample,
                reason="stream_end",
                events=events,
            )

        if wait_async:
            events.extend(self.wait_async(timeout=10.0))
        else:
            events.extend(self._drain_bss_results())

        self._stop_bss_worker(wait=wait_async)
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
        if self._diar_buffer.size == 0 and self._diar_buffer_start is not None:
            pass  # keep start for next append; overwritten when empty at chunk start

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

        cue: Optional[np.ndarray] = None
        cue_source = "none"
        if (
            track.speaker_id
            and cfg.tse_use_enrolled_cue
            and self.registry is not None
        ):
            cue = self.registry.cue_for(
                track.speaker_id, query=track.embedding
            )
            if cue is not None:
                cue_source = "registry"
        if cue is None and track.embedding is not None:
            cue = track.embedding
            cue_source = "track"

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

        route_source = "raw"
        route_reason = "single_speaker"
        degraded = False
        route_audio = clean_audio

        if not overlap:
            self.metrics.inc("raw_routes")
        else:
            tse_ok = False
            if cfg.tse_enabled and self.tse is not None and cue is not None:
                try:
                    cue_arr = np.asarray(cue, dtype=np.float32)
                    if (
                        cue_arr.ndim != 1
                        or cue_arr.size == 0
                        or not np.all(np.isfinite(cue_arr))
                        or float(np.linalg.norm(cue_arr)) <= 1e-8
                    ):
                        raise ValueError("invalid target cue")
                    tse_out = self.tse.extract(
                        clean_audio, cue_arr.copy(), cfg.sample_rate
                    )
                    tse_arr = np.asarray(tse_out, dtype=np.float32)
                    if tse_arr.ndim != 1 or tse_arr.size != clean_audio.size:
                        raise ValueError("TSE output length mismatch")
                    if not np.all(np.isfinite(tse_arr)):
                        raise ValueError("TSE output contains non-finite samples")
                    route_audio = tse_arr
                    route_source = "tse"
                    route_reason = f"overlap_tse_{cue_source}"
                    degraded = False
                    tse_ok = True
                    self.metrics.inc("tse_routes")
                except Exception:
                    self.metrics.inc("tse_errors")
            if not tse_ok:
                route_source = "raw_degraded"
                degraded = True
                if not cfg.tse_enabled:
                    route_reason = "tse_disabled"
                elif self.tse is None:
                    route_reason = "tse_unavailable"
                elif cue is None:
                    route_reason = "no_cue"
                else:
                    route_reason = "tse_failed"
                self.metrics.inc("raw_routes")
                self._submit_bss(
                    utt.utt_id, clean_audio, utt.start_sample, end_sample
                )

        try:
            asr_res = self.asr.transcribe(
                route_audio, audio_start, audio_end, cfg.sample_rate
            )
        except Exception:
            self.metrics.inc("asr_errors")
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
        raw_text = (asr_res.text or "").strip()
        if not raw_text:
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

        decision = self.floor.decide(text, track.label, at_sample=end_sample)
        identity_conf = float(track.identity_confidence) if track.speaker_id else 0.0
        segment = SpeakerSegment(
            speaker_id=track.label,
            text=text,
            confidence=identity_conf,
            source=route_source,
        )
        event = TurnFinalEvent(
            utt_id=utt.utt_id,
            start_sample=utt.start_sample,
            end_sample=end_sample,
            speech_start_sample=speech_start,
            speech_end_sample=speech_end,
            speaker_id=track.label,
            identity_confidence=identity_conf,
            speaker_slot=int(track.slot),
            track_id=track.track_id,
            overlap=bool(overlap),
            overlap_ratio=float(overlap_ratio),
            source=route_source,
            text=text,
            language=asr_res.language,
            emotion=asr_res.emotion,
            events=tuple(asr_res.events),
            revision=1,
            degraded=bool(degraded),
            trigger_dialogue=bool(decision.trigger),
            floor_reason=decision.reason,
            route_reason=route_reason,
            segments=(segment,),
        )
        self.arbiter.register_final(event)
        events.append(event)
        self._remember_transcript(text)
        self.metrics.inc("utterances_finalized")
        if overlap:
            self.metrics.inc("overlap_utterances")
        if track.speaker_id:
            self.metrics.inc("identities_resolved")
        else:
            self.metrics.inc("identities_unknown")

    # ------------------------------------------------------------------
    # Async BSS
    # ------------------------------------------------------------------
    def _submit_bss(
        self,
        utt_id: str,
        audio: np.ndarray,
        start_sample: int,
        end_sample: int,
    ) -> bool:
        cfg = self.config
        if not cfg.bss_enabled or self.bss is None or self._bss_queue is None:
            return False
        job = _BssJob(
            utt_id=utt_id,
            audio=np.array(audio, dtype=np.float32, copy=True),
            start_sample=int(start_sample),
            end_sample=int(end_sample),
            context=self._recent_context(),
        )
        self.metrics.inc("bss_deferred_jobs")
        if cfg.bss_async:
            try:
                self._bss_queue.put_nowait(job)
            except queue.Full:
                self.metrics.inc("bss_dropped_jobs")
                return False
            with self._bss_cond:
                self._bss_pending += 1
            self._ensure_bss_worker()
            return True
        with self._bss_cond:
            self._bss_pending += 1
        try:
            result = self._run_bss_job(job)
            self._bss_results.put(result)
        finally:
            with self._bss_cond:
                self._bss_pending = max(0, self._bss_pending - 1)
                self._bss_cond.notify_all()
        return True

    def _ensure_bss_worker(self) -> None:
        if self._bss_worker is not None and self._bss_worker.is_alive():
            return
        self._bss_worker = threading.Thread(
            target=self._bss_worker_loop,
            name="rvi-bss-worker",
            daemon=True,
        )
        self._bss_worker.start()

    def _bss_worker_loop(self) -> None:
        assert self._bss_queue is not None
        while True:
            job = self._bss_queue.get()
            try:
                if job is None:
                    return
                result = self._run_bss_job(job)
                self._bss_results.put(result)
            finally:
                if job is not None:
                    with self._bss_cond:
                        self._bss_pending = max(0, self._bss_pending - 1)
                        self._bss_cond.notify_all()
                    self._bss_queue.task_done()
                else:
                    self._bss_queue.task_done()

    def _run_bss_job(self, job: _BssJob) -> BssJobResult:
        cfg = self.config
        try:
            assert self.bss is not None
            sources = self.bss.separate(
                job.audio.copy(),
                sample_rate=cfg.sample_rate,
                max_sources=cfg.bss_max_sources,
            )
            source_list = list(sources or [])[: cfg.bss_max_sources]
            segments: List[SpeakerSegment] = []
            for i, src in enumerate(source_list):
                src_audio = np.asarray(
                    getattr(src, "audio", src), dtype=np.float32
                )
                if src_audio.ndim != 1 or src_audio.size == 0:
                    raise ValueError("BSS source must be non-empty mono 1-D audio")
                if not np.all(np.isfinite(src_audio)):
                    raise ValueError("BSS source contains non-finite samples")
                speaker_id = f"unknown_bss_{i + 1}"
                confidence = 0.0
                if self.voiceprint is not None and self.registry is not None:
                    try:
                        embedding = self.voiceprint.extract(
                            src_audio, cfg.sample_rate
                        )
                        ident = self.registry.identify(embedding)
                        if ident.matched and ident.speaker_id:
                            speaker_id = ident.speaker_id
                            confidence = float(ident.score)
                    except Exception:
                        self.metrics.inc("voiceprint_errors")
                asr_res = self.asr.transcribe(
                    src_audio,
                    int(job.start_sample),
                    int(job.end_sample),
                    cfg.sample_rate,
                )
                raw_text = (asr_res.text or "").strip()
                if not raw_text:
                    continue
                text = self._correct_transcript(
                    raw_text,
                    speaker_id=speaker_id,
                    language=asr_res.language,
                    context=job.context,
                )
                segments.append(
                    SpeakerSegment(
                        speaker_id=speaker_id,
                        text=text,
                        confidence=confidence,
                        source="bss",
                    )
                )
            return BssJobResult(
                utt_id=job.utt_id, segments=tuple(segments), error=None
            )
        except Exception as exc:
            return BssJobResult(
                utt_id=job.utt_id,
                segments=(),
                error=str(exc) or exc.__class__.__name__,
            )

    def _drain_bss_results(self) -> List[object]:
        events: List[object] = []
        while True:
            try:
                result = self._bss_results.get_nowait()
            except queue.Empty:
                break
            if result.error is not None:
                self.metrics.inc("bss_failed_jobs")
                continue
            if not result.segments:
                self.metrics.inc("bss_revisions_suppressed")
                continue
            if self.arbiter.canonical_of(result.utt_id) is None:
                # Primary ASR failed/discarded; a late BSS result has nothing
                # to revise.
                continue
            try:
                revision = self.arbiter.build_revision(
                    result.utt_id, result.segments, source="bss"
                )
            except KeyError:
                continue
            if revision is None:
                self.metrics.inc("bss_revisions_suppressed")
            else:
                self.metrics.inc("bss_revisions_emitted")
                events.append(revision)
        return events

    def _stop_bss_worker(self, wait: bool) -> None:
        if self._bss_worker is None or self._bss_queue is None:
            return
        if self._bss_worker.is_alive():
            try:
                self._bss_queue.put(None, timeout=1.0)
            except queue.Full:
                return
            if wait:
                self._bss_worker.join(timeout=5.0)
        self._bss_worker = None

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
