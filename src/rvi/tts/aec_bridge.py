"""Business-side bridge from TtsSession to the AEC engine ref/tts_active."""

from __future__ import annotations

from typing import Optional

from .session import TtsSession
from .types import PlaybackAecSnapshot


class TtsAecBridge:
    """Adapts a :class:`TtsSession` to the engine's AEC reference contract."""

    def __init__(self, session: Optional[TtsSession] = None) -> None:
        self._session: Optional[TtsSession] = None
        if session is not None:
            self.attach(session)

    @property
    def session(self) -> Optional[TtsSession]:
        return self._session

    def attach(self, session: Optional[TtsSession]) -> None:
        if session is not None and not hasattr(session, "reference_for_chunk"):
            raise TypeError("session must provide reference_for_chunk()")
        self._session = session

    def snapshot_for_chunk(
        self, chunk_start_sample: int, n_samples: int
    ) -> PlaybackAecSnapshot:
        session = self._session
        if session is None:
            return PlaybackAecSnapshot(
                ref=None,
                tts_active=False,
                reference_quality="missing",
                playback_epoch=0,
            )
        ref = session.reference_for_chunk(chunk_start_sample, n_samples)
        active = bool(session.is_tts_active)
        quality = "aligned" if ref is not None else "missing"
        return PlaybackAecSnapshot(
            ref=ref,
            tts_active=active,
            reference_quality=quality,
            playback_epoch=int(getattr(session, "playback_epoch", 0)),
        )


__all__ = ["TtsAecBridge"]
