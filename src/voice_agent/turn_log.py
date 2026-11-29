"""One structured info line per agent turn, and one per barge-in: counts and timings only.

Why they exist: a spoken answer that is cut off could be a barge-in, or the audio ending early,
and nothing recorded which. A turn line says how much audio the model sent, how much was actually
played, and why the turn ended. A transcript or an answer is never logged: the user's words appear
only as a word COUNT.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from typing import Any

logger = logging.getLogger("voice_agent")

INTERRUPT_LOG_DELAY_S = 1.5  # an interrupted turn waits this long for the transcript that caused it
PCM_BYTES_PER_S = 24000 * 2


def fields_line(event: str, **fields: Any) -> str:
    """``event k=v k=v``: floats at two decimals, None as ``-``, spaces never inside a value."""

    def show(value: Any) -> str:
        if value is None:
            return "-"
        if isinstance(value, float):
            return f"{value:.2f}"
        return str(value).replace(" ", "_")

    return event + "".join(f" {k}={show(v)}" for k, v in fields.items())


def log_cascade_turn(*, call_id: str, turn_id: int, rounds: int, first_text_s: float | None, end: str) -> None:
    logger.info(
        fields_line(
            "turn",
            call_id=call_id,
            turn_id=turn_id,
            mode="cascade",
            rounds=rounds,
            first_audio_s=first_text_s,
            end=end,
        )
    )


class TurnStats:
    """What happened in one audio-mode turn; ``emit_when_ready`` writes the line once the turn is over.

    The turn is over when llm_node has finished and tts_node has (the played audio is final), or
    when no tts_node will come (the turn was cancelled before its speech started).
    """

    def __init__(self, *, call_id: str, turn_id: int, handle: Any = None, clock: Callable[[], float] = time.monotonic):
        self.call_id, self.turn_id, self.handle, self._clock = call_id, turn_id, handle, clock
        self.started = clock()
        self.mode = "audio"
        self.rounds = 0
        self.first_audio_s: float | None = None
        self.audio_in_bytes = 0
        self.played_s = 0.0
        self.failed = False
        self.fell_back = False
        self.llm_done = False
        self.tts_done = False
        self.tts_expected = True
        self.emitted = False
        self.user_words: Callable[[float], int] = lambda since: 0

    def received(self, pcm: bytes) -> None:
        self.audio_in_bytes += len(pcm)

    def played(self, seconds: float) -> None:
        self.played_s += seconds

    def first_audio(self) -> None:
        if self.first_audio_s is None:
            self.first_audio_s = self._clock() - self.started

    def interrupted(self) -> bool:
        return bool(getattr(self.handle, "interrupted", False))

    def reason(self) -> str:
        if self.interrupted():
            return "interrupted"
        if self.fell_back:
            return "fallback"
        return "error" if self.failed else "complete"

    def emit_when_ready(self, *, delay_s: float | None = None) -> None:
        if self.emitted or not self.llm_done or not (self.tts_done or not self.tts_expected):
            return
        self.emitted = True
        delay = INTERRUPT_LOG_DELAY_S if delay_s is None else delay_s
        if self.interrupted() and delay > 0:
            try:
                asyncio.get_running_loop().call_later(delay, self._write)
                return
            except RuntimeError:  # no loop (teardown): write what is known now
                pass
        self._write()

    def _write(self) -> None:
        interrupted = self.interrupted()
        reason = self.reason()
        source = getattr(self.handle, "_interrupt_source", None) if interrupted else None
        logger.info(
            fields_line(
                "turn",
                call_id=self.call_id,
                turn_id=self.turn_id,
                mode=self.mode,
                rounds=self.rounds,
                first_audio_s=self.first_audio_s,
                audio_in_s=self.audio_in_bytes / PCM_BYTES_PER_S,
                audio_played_s=self.played_s,
                end=reason,
                interrupted_by=source,
                user_words=self.user_words(self.started) if interrupted else None,
            )
        )


class BargeInLog:
    """Logs each barge-in (the user speaking while the agent speaks) and how LiveKit later classified it."""

    def __init__(self, call_id: str, *, clock: Callable[[], float] = time.monotonic) -> None:
        self.call_id, self._clock = call_id, clock
        self._speaking_since: float | None = None
        self.count = 0

    def agent_state(self, new_state: str) -> None:
        self._speaking_since = self._clock() if new_state == "speaking" else None

    def user_state(self, new_state: str) -> None:
        if new_state != "speaking" or self._speaking_since is None:
            return
        self.count += 1
        logger.info(
            fields_line(
                "barge_in",
                call_id=self.call_id,
                n=self.count,
                agent_speaking_s=self._clock() - self._speaking_since,
            )
        )

    def false_interruption(self, resumed: bool) -> None:
        """LiveKit decided the last interruption was not real (no words followed); ``resumed``: it spoke on."""
        logger.info(fields_line("barge_in_classified", call_id=self.call_id, n=self.count, false=True, resumed=resumed))
