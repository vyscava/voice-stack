"""One voice: the fixed lines of an audio-mode call, spoken by the audio model itself.

The greeting, the think and progress fillers and the apology are fixed text. Played through
the normal TTS they would be a second voice next to the talking model's. So they are rendered
once with the audio model, in AGENT_AUDIO_VOICE, kept as PCM, and played from the cache.

Rendering runs in the background from worker start and never delays a call: a call uses
whatever is ready, and a line with no clip is spoken by the TTS (the only way to mix voices,
and only until the render finishes).
"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import AsyncIterator
from typing import Any

from livekit import rtc

from core.settings import Settings
from voice_agent import metrics
from voice_agent.audio_brain import SAMPLE_RATE, AudioError, AudioTurn, Pcm, build_audio_turn
from voice_agent.audio_queue import FrameBuilder
from voice_agent.fillers import parse_phrases

logger = logging.getLogger("voice_agent")

RENDER_SYSTEM = (
    "You are a voice. Say exactly the text you are given, word for word, in a warm natural tone. "
    "Add nothing and answer nothing."
)
RENDER_TIMEOUT_S = 20.0
RETRY_S = 60.0
MAX_PASSES = 5


def clip_lines(settings: Settings) -> list[str]:
    """Every fixed line of a call, in order and without duplicates."""
    lines = [settings.AGENT_GREETING]
    for raw in (settings.AGENT_MSG_FILLER, settings.AGENT_MSG_FILLER_PT):
        lines += parse_phrases(raw)
    for raw in (settings.AGENT_MSG_PROGRESS, settings.AGENT_MSG_PROGRESS_PT):
        lines += parse_phrases(raw)
    lines += [settings.AGENT_MSG_APOLOGY, settings.AGENT_MSG_APOLOGY_PT]
    return list(dict.fromkeys(line.strip() for line in lines if line and line.strip()))


class ClipCache:
    """PCM16 24 kHz clips by (model, voice, text): a changed voice never plays an old clip."""

    def __init__(self) -> None:
        self._clips: dict[tuple[str, str, str], bytes] = {}

    def get(self, model: str, voice: str, text: str) -> bytes | None:
        return self._clips.get((model, voice, text.strip()))

    def put(self, model: str, voice: str, text: str, pcm: bytes) -> None:
        self._clips[(model, voice, text.strip())] = pcm


_shared = ClipCache()


def shared_clips() -> ClipCache:
    """The process's clips (one cache for every call)."""
    return _shared


async def frames_of(pcm: bytes) -> AsyncIterator[rtc.AudioFrame]:
    """A clip as 20 ms frames (what ``session.say(audio=...)`` takes)."""
    builder = FrameBuilder(SAMPLE_RATE)
    for frame in builder.push(pcm) + builder.flush():
        yield frame


async def render_clip(turn: AudioTurn, text: str, *, timeout_s: float = RENDER_TIMEOUT_S) -> bytes:
    messages = [
        {"role": "system", "content": RENDER_SYSTEM},
        {"role": "user", "content": f"Repeat exactly: {text}"},
    ]

    async def collect() -> bytes:
        return b"".join([e.data async for e in turn.stream(messages) if isinstance(e, Pcm)])

    try:
        pcm = await asyncio.wait_for(collect(), timeout=timeout_s)
    except (asyncio.TimeoutError, TimeoutError):
        raise AudioError(f"clip render timed out after {timeout_s}s") from None
    if not pcm:
        raise AudioError("clip render produced no audio")
    return pcm


async def render_missing(settings: Settings, cache: ClipCache, turn: AudioTurn) -> int:
    """Render each line that has no clip yet. Returns how many are still missing."""
    model, voice = settings.AGENT_AUDIO_MODEL, settings.AGENT_AUDIO_VOICE
    missing = 0
    for line in clip_lines(settings):
        if cache.get(model, voice, line) is not None:
            continue
        try:
            cache.put(model, voice, line, await render_clip(turn, line))
        except AudioError as exc:  # the line is spoken by the TTS until a later pass succeeds
            logger.warning(f"audio clip not rendered: {exc}")
            missing += 1
    return missing


def start_clip_render(settings: Settings) -> threading.Thread:
    """Render the call's fixed lines in the background, on a thread with its own loop."""

    async def main() -> None:
        turn = build_audio_turn(settings)
        try:
            for _ in range(MAX_PASSES):
                if await render_missing(settings, shared_clips(), turn) == 0:
                    logger.info("audio clips rendered")
                    return
                await asyncio.sleep(RETRY_S)
        finally:
            await turn.aclose()

    thread = threading.Thread(target=lambda: asyncio.run(main()), name="voice-agent-clips", daemon=True)
    thread.start()
    return thread


async def say_greeting(session: Any, settings: Settings, *, clips: ClipCache | None) -> None:
    """The greeting, in the audio model's voice when its clip is ready (``clips`` None: plain TTS)."""
    text = settings.AGENT_GREETING
    clip = clips.get(settings.AGENT_AUDIO_MODEL, settings.AGENT_AUDIO_VOICE, text) if clips is not None else None
    if clips is not None:
        metrics.AUDIO_CLIPS.labels(source="cached" if clip else "tts").inc()
    if clip:
        await session.say(text, audio=frames_of(clip))
    else:
        await session.say(text)
