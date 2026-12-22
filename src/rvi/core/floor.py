"""Turn-taking / floor decision policy."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional, Set, Tuple

from ..config import EngineConfig

_PUNCT_RE = re.compile(r"[\s，。！？、,.!?;；:：~～…\-_/\\\"'“”‘’（）()\[\]【】]+")

DEFAULT_BACKCHANNELS: Tuple[str, ...] = (
    "嗯",
    "嗯嗯",
    "哦",
    "啊",
    "对",
    "是的",
    "好的",
    "好",
    "行",
    "哈哈",
    "ok",
    "okay",
)


def normalize_text(text: str) -> str:
    return _PUNCT_RE.sub("", (text or "").strip().lower())


@dataclass(frozen=True)
class FloorDecision:
    trigger: bool
    reason: str
    speaker_key: str = ""


class FloorManager:
    def __init__(
        self,
        wake_words: Iterable[str] = ("小伴",),
        backchannels: Iterable[str] = DEFAULT_BACKCHANNELS,
        active_dialog_window_samples: int = 320000,
        require_wake_word_for_new_speaker: bool = True,
    ) -> None:
        if active_dialog_window_samples <= 0:
            raise ValueError("active_dialog_window_samples must be positive")
        self.wake_words = tuple(
            normalize_text(w) for w in wake_words if normalize_text(w)
        )
        if not self.wake_words:
            raise ValueError("wake_words must contain at least one non-empty word")
        self.backchannels: Set[str] = {
            normalize_text(b) for b in backchannels if normalize_text(b)
        }
        self.active_dialog_window_samples = int(active_dialog_window_samples)
        self.require_wake_word_for_new_speaker = bool(
            require_wake_word_for_new_speaker
        )
        self._current_speaker: Optional[str] = None
        self._last_active_sample: Optional[int] = None

    @classmethod
    def from_config(cls, config: EngineConfig) -> "FloorManager":
        return cls(
            wake_words=config.wake_words,
            backchannels=config.backchannels,
            active_dialog_window_samples=config.active_dialog_window_samples,
            require_wake_word_for_new_speaker=config.require_wake_word_for_new_speaker,
        )

    @property
    def current_speaker(self) -> Optional[str]:
        return self._current_speaker

    @property
    def last_active_sample(self) -> Optional[int]:
        return self._last_active_sample

    def reset(self) -> None:
        self._current_speaker = None
        self._last_active_sample = None

    def refresh(self, at_sample: int) -> None:
        """Refresh the active dialog window (called when TTS stops)."""
        if self._current_speaker is not None:
            self._last_active_sample = int(at_sample)

    def _expire_if_needed(self, at_sample: int) -> None:
        if self._current_speaker is None or self._last_active_sample is None:
            return
        if int(at_sample) - self._last_active_sample > self.active_dialog_window_samples:
            self._current_speaker = None
            self._last_active_sample = None

    def decide(self, text: str, speaker_key: str, at_sample: int) -> FloorDecision:
        compact = normalize_text(text)
        at = int(at_sample)
        if not compact:
            return FloorDecision(False, "empty", speaker_key)
        if any(word in compact for word in self.wake_words):
            self._current_speaker = speaker_key
            self._last_active_sample = at
            return FloorDecision(True, "wake_word", speaker_key)
        if compact in self.backchannels:
            return FloorDecision(False, "backchannel", speaker_key)
        self._expire_if_needed(at)
        if self._current_speaker is not None:
            if speaker_key == self._current_speaker:
                self._last_active_sample = at
                return FloorDecision(True, "active_dialog", speaker_key)
            return FloorDecision(False, "other_speaker", speaker_key)
        if not self.require_wake_word_for_new_speaker:
            self._current_speaker = speaker_key
            self._last_active_sample = at
            return FloorDecision(True, "first_turn", speaker_key)
        return FloorDecision(False, "no_wake_word", speaker_key)


__all__ = [
    "DEFAULT_BACKCHANNELS",
    "FloorDecision",
    "FloorManager",
    "normalize_text",
]
