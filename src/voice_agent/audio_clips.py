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
import difflib
import logging
import re
import threading
import time
from collections.abc import AsyncIterator
from typing import Any

from livekit import rtc

from core.settings import Settings
from voice_agent import metrics
from voice_agent.audio_brain import SAMPLE_RATE, AudioError, AudioTurn, ClipRejected, Pcm, Transcript, build_audio_turn
from voice_agent.audio_queue import FrameBuilder
from voice_agent.fillers import parse_phrases

logger = logging.getLogger("voice_agent")

RENDER_SYSTEM = (
    "You are a voice. Say exactly the text you are given, word for word, in a warm natural tone. "
    "Add nothing and answer nothing."
)
RENDER_TIMEOUT_S = 20.0
RENDER_CONCURRENCY = 3
RETRY_S = 60.0
MAX_BACKOFF_S = 600.0
MAX_PASSES = 5
RETRIGGER_S = 300.0  # a call finding a line missing starts another render at most this often
MIN_MATCH = 0.85  # transcript vs line, after normalizing
MAX_CLIP_S = 15.0


def clip_lines(settings: Settings) -> list[str]:
    """Every fixed line of a call, in order and without duplicates."""
    lines = [settings.AGENT_GREETING]
    for raw in (settings.AGENT_MSG_FILLER, settings.AGENT_MSG_FILLER_PT):
        lines += parse_phrases(raw)
    for raw in (settings.AGENT_MSG_PROGRESS, settings.AGENT_MSG_PROGRESS_PT):
        lines += parse_phrases(raw)
    lines += [settings.AGENT_MSG_APOLOGY, settings.AGENT_MSG_APOLOGY_PT]
    lines += [settings.AGENT_MSG_SESSION_RESET, settings.AGENT_MSG_SESSION_RESET_PT]
    lines += [settings.AGENT_MSG_SESSION_FRESH, settings.AGENT_MSG_SESSION_FRESH_PT]
    return list(dict.fromkeys(line.strip() for line in lines if line and line.strip()))


class ClipCache:
    """PCM16 24 kHz clips by (model, voice, text): a changed voice never plays an old clip."""

    def __init__(self) -> None:
        # Plain dict shared by the render thread and every call's loop: single get/put are atomic under the GIL.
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


def _normal(text: str) -> str:
    return re.sub(r"\W+", "", text.lower())


def duration_bounds(text: str) -> tuple[float, float]:
    """Plausible seconds of speech for ``text``: about 6 to 25 characters a second (2 s floor on the upper
    bound for very short lines, which carry lead-in silence), never over 15 s."""
    return len(text) / 25, min(max(len(text) / 6, 2.0), MAX_CLIP_S)


async def render_clip(turn: AudioTurn, text: str, *, timeout_s: float = RENDER_TIMEOUT_S) -> bytes:
    """The audio model saying ``text``, or an AudioError (the clip is then not used).

    A model may answer a greeting that is a question instead of repeating it, so the transcript
    must match the line and the audio must last about as long as the line takes to say.
    """
    messages = [
        {"role": "system", "content": RENDER_SYSTEM},
        {"role": "user", "content": f"Repeat exactly: {text}"},
    ]

    async def collect() -> tuple[bytes, str]:
        pcm, spoken = [], []
        async for event in turn.stream(messages):
            if isinstance(event, Pcm):
                pcm.append(event.data)
            elif isinstance(event, Transcript):
                spoken.append(event.text)
        return b"".join(pcm), "".join(spoken)

    try:
        pcm, spoken = await asyncio.wait_for(collect(), timeout=timeout_s)
    except (asyncio.TimeoutError, TimeoutError):
        raise AudioError(f"clip render timed out after {timeout_s}s") from None
    if not pcm:
        raise AudioError("clip render produced no audio")
    seconds = len(pcm) / 2 / SAMPLE_RATE
    low, high = duration_bounds(text)
    if not low <= seconds <= high:
        _reject(text, spoken, f"{seconds:.1f}s is outside {low:.1f}-{high:.1f}s")
    if spoken.strip():
        ratio = difflib.SequenceMatcher(None, _normal(text), _normal(spoken)).ratio()
        if ratio < MIN_MATCH:
            _reject(text, spoken, f"transcript matches only {ratio:.2f}")
    return pcm


def _reject(text: str, spoken: str, why: str) -> None:
    logger.warning(f"audio clip rejected ({why}): wanted {text!r}, the model said {spoken!r}")
    raise ClipRejected(f"clip render did not repeat the line: {why}")


async def render_missing(settings: Settings, cache: ClipCache, turn: AudioTurn) -> tuple[int, bool]:
    """Render the lines that have no clip, up to RENDER_CONCURRENCY at a time, the greeting first.

    The first service failure stops the pass (a rejected clip does not): lines not started are left,
    in-flight ones finish, and a failing service is not hit with the rest. Returns
    (lines still missing, whether a failure was permanent).
    """
    model, voice = settings.AGENT_AUDIO_MODEL, settings.AGENT_AUDIO_VOICE
    lines = [line for line in clip_lines(settings) if cache.get(model, voice, line) is None]
    slots = asyncio.Semaphore(RENDER_CONCURRENCY)  # taken in creation order: the greeting is first
    stop = asyncio.Event()
    permanent = False

    async def one(line: str) -> bool:
        nonlocal permanent
        async with slots:
            if stop.is_set():
                return False
            try:
                cache.put(model, voice, line, await render_clip(turn, line))
                return True
            except AudioError as exc:
                logger.warning(f"audio clip not rendered: {exc}")
                permanent = permanent or exc.permanent
                if not isinstance(exc, ClipRejected):  # one bad line says nothing about the service
                    stop.set()
                return False

    done = await asyncio.gather(*(one(line) for line in lines))
    return done.count(False), permanent


_state_lock = threading.Lock()
_thread: threading.Thread | None = None
#: (model, voice) → when the service last refused it with a client error (401/402/403).
#: A SET of these never expired, so a rotated key or topped-up credits could not
#: bring the voice back until the worker restarted (#39). The refusal is
#: remembered for GAVE_UP_TTL_S and then re-tried: a key fix is exactly the kind
#: of change that happens while the worker keeps running.
_gave_up: dict[tuple[str, str], float] = {}
GAVE_UP_TTL_S = 3600.0
_last_start = 0.0


def _render_thread(settings: Settings) -> None:
    async def main() -> None:
        turn = build_audio_turn(settings)
        key = (settings.AGENT_AUDIO_MODEL, settings.AGENT_AUDIO_VOICE)
        missing = 0
        try:
            for attempt in range(MAX_PASSES):
                missing, permanent = await render_missing(settings, shared_clips(), turn)
                if missing == 0:
                    logger.info("audio clips rendered")
                    return
                if permanent:  # a bad voice or model: retrying cannot help - for now
                    with _state_lock:
                        _gave_up[key] = time.monotonic()
                    break
                await asyncio.sleep(min(RETRY_S * 2**attempt, MAX_BACKOFF_S))
            logger.error(f"audio clips: giving up with {missing} lines not rendered; the TTS speaks them")
        finally:
            await turn.aclose()

    asyncio.run(main())


def _gave_up_recently(key: tuple[str, str]) -> bool:
    """True while a client-error refusal for this model/voice is still fresh.

    Expiry is the point: a permanent-looking refusal is often a rotated key or
    an empty balance, both fixed without a restart. Forgetting the refusal after
    GAVE_UP_TTL_S costs one failed render and restores the voice.
    """
    at = _gave_up.get(key)
    if at is None:
        return False
    if time.monotonic() - at < GAVE_UP_TTL_S:
        return True
    del _gave_up[key]
    return False


def start_clip_render(settings: Settings, *, min_interval_s: float = 0.0) -> threading.Thread | None:
    """Render the call's fixed lines in the background, on a thread with its own loop.

    One render at a time. ``min_interval_s`` spaces re-triggers (a call that finds a line still
    missing); a render that gave up on a client error is not started again.
    """
    global _thread, _last_start
    with _state_lock:
        if _thread is not None and _thread.is_alive():
            return None
        if _gave_up_recently((settings.AGENT_AUDIO_MODEL, settings.AGENT_AUDIO_VOICE)):
            return None
        if time.monotonic() - _last_start < min_interval_s:
            return None
        _last_start = time.monotonic()
        _thread = threading.Thread(target=_render_thread, args=(settings,), name="voice-agent-clips", daemon=True)
        _thread.start()
        return _thread


def ensure_clips(settings: Settings, cache: ClipCache) -> None:
    """Called at the start of an audio-mode call: re-trigger the render if a line is still missing."""
    model, voice = settings.AGENT_AUDIO_MODEL, settings.AGENT_AUDIO_VOICE
    if any(cache.get(model, voice, line) is None for line in clip_lines(settings)):
        start_clip_render(settings, min_interval_s=RETRIGGER_S)


def say_fixed(session: Any, settings: Settings, text: str, *, clips: ClipCache | None) -> Any:
    """Queue one fixed line, in the audio model's voice when its clip is ready (``clips`` None: plain TTS).

    Returns LiveKit's speech handle, which can be awaited for the end of the playout.
    """
    clip = clips.get(settings.AGENT_AUDIO_MODEL, settings.AGENT_AUDIO_VOICE, text) if clips is not None else None
    if clips is not None:
        metrics.AUDIO_CLIPS.labels(source="cached" if clip else "tts").inc()
    if clip:
        return session.say(text, audio=frames_of(clip))
    return session.say(text)


async def say_greeting(session: Any, settings: Settings, *, clips: ClipCache | None) -> None:
    """The greeting, said to its end."""
    await say_fixed(session, settings, settings.AGENT_GREETING, clips=clips)
