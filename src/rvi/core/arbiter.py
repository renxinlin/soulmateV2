"""Canonical transcript storage and asynchronous BSS revision arbitration."""

from __future__ import annotations

import threading
from dataclasses import replace
from typing import Dict, List, Optional, Sequence, Tuple

from ..types import SpeakerSegment, TurnFinalEvent, TurnRevisionEvent


def _dedup_segments(
    segments: Sequence[SpeakerSegment],
) -> List[SpeakerSegment]:
    """Drop empty transcripts and exact duplicate (speaker, text) entries."""
    order: List[Tuple[str, str]] = []
    best: Dict[Tuple[str, str], SpeakerSegment] = {}
    for seg in segments:
        text = (seg.text or "").strip()
        if not text:
            continue
        key = (str(seg.speaker_id), text)
        if key not in best:
            order.append(key)
            best[key] = SpeakerSegment(
                speaker_id=str(seg.speaker_id),
                text=text,
                confidence=float(seg.confidence),
                source=str(seg.source),
            )
        elif float(seg.confidence) > best[key].confidence:
            prev = best[key]
            best[key] = SpeakerSegment(
                speaker_id=prev.speaker_id,
                text=prev.text,
                confidence=float(seg.confidence),
                source=prev.source,
            )
    return [best[key] for key in order]


class ResultArbiter:
    def __init__(self) -> None:
        self._canonical: Dict[str, TurnFinalEvent] = {}
        self._lock = threading.RLock()

    @property
    def canonical(self) -> Dict[str, TurnFinalEvent]:
        with self._lock:
            return dict(self._canonical)

    def register_final(self, event: TurnFinalEvent) -> None:
        if not event.utt_id:
            raise ValueError("TurnFinalEvent requires utt_id")
        with self._lock:
            self._canonical[event.utt_id] = event

    def canonical_of(self, utt_id: str) -> Optional[TurnFinalEvent]:
        with self._lock:
            return self._canonical.get(utt_id)

    def build_revision(
        self,
        utt_id: str,
        segments: Sequence[SpeakerSegment],
        source: str = "bss",
    ) -> Optional[TurnRevisionEvent]:
        dedup = _dedup_segments(segments)
        with self._lock:
            canonical = self._canonical.get(utt_id)
            if canonical is None:
                raise KeyError(f"unknown utterance {utt_id!r}")
            if not dedup:
                return None
            if canonical.segments:
                canonical_pairs = [
                    (seg.speaker_id, (seg.text or "").strip())
                    for seg in canonical.segments
                ]
            else:
                canonical_pairs = [(canonical.speaker_id, canonical.text.strip())]
            new_pairs = [(seg.speaker_id, seg.text) for seg in dedup]
            if new_pairs == canonical_pairs:
                return None
            new_revision = int(canonical.revision) + 1
            combined_text = " ".join(seg.text for seg in dedup)
            revision = TurnRevisionEvent(
                utt_id=utt_id,
                revision=new_revision,
                revision_of=utt_id,
                start_sample=canonical.start_sample,
                end_sample=canonical.end_sample,
                text=combined_text,
                segments=tuple(dedup),
                source=source,
                overlap=True,
                trigger_dialogue=False,
                floor_reason="revision_only",
            )
            self._canonical[utt_id] = replace(
                canonical,
                revision=new_revision,
                text=combined_text,
                segments=tuple(dedup),
            )
            return revision

    def all_canonical(self) -> List[TurnFinalEvent]:
        with self._lock:
            return list(self._canonical.values())

    def clear(self) -> None:
        with self._lock:
            self._canonical.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._canonical)


__all__ = ["ResultArbiter"]
