"""What an audio turn plays: the per-turn queue, 20 ms framing, and text segments for the TTS.

Items on a ``TurnChannel`` are ``("pcm", bytes)`` model audio, ``("tts", str)`` a line for the
normal TTS (or a ``FlushSentinel``: end of that line), and ``("end", None)``.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

from livekit import rtc
from livekit.agents import FlushSentinel

from voice_agent.audio_brain import SAMPLE_RATE

FRAME_MS = 20


def current_speech_handle() -> Any:
    """The LiveKit speech this task belongs to, or None outside one.

    LiveKit sets it (a context variable) when it creates the speech's task; the llm and tts
    inference tasks of that speech are created from it and inherit it, so the two nodes of one
    reply see the same handle while a ``session.say`` has its own.
    """
    try:
        from livekit.agents.voice.agent_activity import _SpeechHandleContextVar
    except ImportError:  # a LiveKit without it: channels are then claimed oldest first
        return None
    return _SpeechHandleContextVar.get(None)


class TurnChannel:
    """What one audio turn plays, in order. ``claimed`` once its tts_node has it."""

    def __init__(self, handle: Any = None) -> None:
        self.queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        self.claimed = False
        self.handle = handle  # the speech it belongs to, when known
        self.stats: Any = None  # the turn's TurnStats (turn_log.py), when logged

    def put(self, kind: str, value: Any = None) -> None:
        self.queue.put_nowait((kind, value))

    def end(self) -> None:
        """Nothing more will play: drop what is queued, release a waiting tts_node."""
        while not self.queue.empty():
            self.queue.get_nowait()
        self.put("end")


class FrameBuilder:
    """PCM16 mono bytes in pieces of any size -> 20 ms ``AudioFrame``s (the rest waits for more)."""

    def __init__(self, sample_rate: int = SAMPLE_RATE) -> None:
        self._rate = sample_rate
        self._size = sample_rate * FRAME_MS // 1000 * 2
        self._buf = bytearray()

    def _frame(self, data: bytes) -> rtc.AudioFrame:
        return rtc.AudioFrame(data, self._rate, 1, len(data) // 2)

    def push(self, data: bytes) -> list[rtc.AudioFrame]:
        self._buf += data
        frames = []
        while len(self._buf) >= self._size:
            frames.append(self._frame(bytes(self._buf[: self._size])))
            del self._buf[: self._size]
        return frames

    def flush(self) -> list[rtc.AudioFrame]:
        whole = len(self._buf) // 2 * 2
        data, self._buf = bytes(self._buf[:whole]), bytearray()
        return [self._frame(data)] if data else []


class Segment:
    """Consecutive ``tts`` strings as one text stream for the TTS.

    A ``FlushSentinel`` ends the segment (it is never passed on: the TTS stream's ``push_text``
    takes strings only), so the stream's input ends and the line is synthesized at once. Any other
    item ends it too, and is kept in ``stopped_on`` for the caller.
    """

    def __init__(self, channel: TurnChannel, first: tuple[str, Any]) -> None:
        self._channel = channel
        self._first: tuple[str, Any] | None = first
        self.stopped_on: tuple[str, Any] | None = None

    async def texts(self) -> AsyncIterator[str]:
        item = self._first
        while item is not None and item[0] == "tts":
            if isinstance(item[1], FlushSentinel):
                return
            yield item[1]
            item = await self._channel.queue.get()
        self.stopped_on = item
