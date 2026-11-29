"""AGENT_BRAIN=audio: the talking model's voice goes to the caller, LiveKit keeps the text.

LiveKit's pipeline is text in the middle: ``llm_node`` yields text, ``tts_node``
turns it into audio, and the chat history, transcription and interruption
truncation all work on that text. A talking model produces both at once, so:

* ``llm_node`` runs the audio turn and yields its TRANSCRIPT as the text.
* Everything that must SOUND goes on a per-turn queue (``TurnChannel``) as
  ``("pcm", bytes)`` model audio, ``("tts", text)`` for lines the normal TTS
  speaks (the filler while the inner brain works, the apology, or the text
  brain's answer after a fallback), and ``("end", None)``.
* ``tts_node`` takes the oldest unclaimed channel, drains its own text input
  (the transcript, already on the queue as audio) and plays the queue. With no
  channel (the greeting, an outbound opening, a call on the cascade) it is the
  plain TTS node.

A turn that fails before its first audio is answered by the text brain through
the same queue; three such failures in a row move the rest of the call to the
text brain (the cascade) alone.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from collections import deque
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator, Callable, Coroutine
from typing import Any

from livekit import rtc
from livekit.agents import FlushSentinel

from core.settings import Settings
from voice_agent import metrics
from voice_agent.audio_brain import (
    ASK_TOOL,
    ASK_TOOL_NAME,
    SAMPLE_RATE,
    AudioError,
    AudioTurn,
    Pcm,
    ToolCall,
    build_audio_turn,
)
from voice_agent.audio_persona import PersonaCache, shared_persona
from voice_agent.brains import Brain, Turn, history_from_chat_items
from voice_agent.worker import VoiceAgent, apology_for

logger = logging.getLogger("voice_agent")

MAX_FAILURES = 3  # consecutive turns that failed before any audio: then the cascade for the call
MAX_TOOL_ROUNDS = 2
FRAME_MS = 20


class TurnChannel:
    """What one audio turn plays, in order. ``claimed`` once its tts_node has it."""

    def __init__(self) -> None:
        self.queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        self.claimed = False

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


class _Fallback(Exception):
    """The turn failed before any audio. ``answer`` is the inner brain's reply when it already has one."""

    def __init__(self, answer: str | None = None) -> None:
        super().__init__("audio turn failed before audio")
        self.answer = answer


class _Turn:
    def __init__(self, number: int) -> None:
        self.number = number
        self.started = time.monotonic()
        self.spoke = False
        self.tool_ran = False
        self.answer: str | None = None  # the inner brain's last answer
        self.failed = False  # ended with an apology or an error after audio began
        self.held: list[str] = []  # transcript not yet released: it is shown only once audio exists


async def ask_inner(brain: Brain, question: str, *, call_id: str, turn_id: int, language: str | None) -> str:
    """The regular brain's answer to one question, as text: the same ``reply`` call the cascade makes."""
    stream = brain.reply([Turn("user", question)], call_id=call_id, turn_id=turn_id, language=language)
    return "".join([c async for c in stream if isinstance(c, str)]).strip()


class AudioVoiceAgent(VoiceAgent):
    def __init__(self, *, audio: AudioTurn, persona: PersonaCache, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._audio = audio
        self._persona = persona
        self._failures = 0
        self._channels: deque[TurnChannel] = deque()

    # ---- llm_node: run the turn, yield the transcript ----------------------------------

    async def llm_node(self, chat_ctx: Any, tools: Any, model_settings: Any) -> AsyncIterator[Any]:
        while self._channels:  # a channel nobody played (its speech never started) is stale
            self._channels.popleft().end()
        if self._failures >= MAX_FAILURES:  # the audio path keeps failing: the cascade, for good
            metrics.AUDIO_TURNS.labels(outcome="fallback").inc()
            async for chunk in super().llm_node(chat_ctx, tools, model_settings):
                yield chunk
            return
        channel = TurnChannel()
        self._channels.append(channel)
        self._turn_id += 1
        turn = _Turn(self._turn_id)
        history = history_from_chat_items(chat_ctx.items, strip_prefixes=self._fillers.phrases())
        completed = False
        fallback: _Fallback | None = None
        try:
            async with contextlib.aclosing(self._run(history, channel, turn)) as pieces:
                try:
                    async for text in pieces:
                        yield text
                except _Fallback as exc:
                    fallback = exc
            if fallback is None:
                self._failures = 0 if not turn.failed else self._failures
                outcome = "error" if turn.failed else ("tool" if turn.tool_ran else "audio")
                metrics.AUDIO_TURNS.labels(outcome=outcome).inc()
            else:
                self._failures += 1
                metrics.AUDIO_TURNS.labels(outcome="fallback").inc()
                async for text in self._answer_by_text(fallback, chat_ctx, tools, model_settings, channel):
                    yield text
            completed = True
        finally:
            if completed:
                channel.put("end")
            else:  # interrupted or crashed: nothing more will play
                with contextlib.suppress(ValueError):
                    self._channels.remove(channel)
                channel.end()

    async def _answer_by_text(
        self, fallback: _Fallback, chat_ctx: Any, tools: Any, model_settings: Any, channel: TurnChannel
    ) -> AsyncIterator[str]:
        """The text brain's answer (the cascade turn) or the answer the inner brain already gave, spoken by TTS."""
        if fallback.answer:
            channel.put("tts", fallback.answer)
            yield fallback.answer
            return
        self._turn_id -= 1  # the cascade numbers its own turn
        async for chunk in super().llm_node(chat_ctx, tools, model_settings):
            if isinstance(chunk, FlushSentinel):
                channel.put("tts", chunk)
            else:
                channel.put("tts", chunk)
                yield chunk

    def _messages(self, history: list[Turn]) -> list[dict[str, Any]]:
        return [{"role": "system", "content": self._persona.prompt()}] + [
            {"role": t.role, "content": t.text} for t in history
        ]

    async def _run(self, history: list[Turn], channel: TurnChannel, turn: _Turn) -> AsyncGenerator[str, None]:
        """Yield the transcript while queueing the audio. Raises ``_Fallback`` before any audio."""
        messages = self._messages(history)
        for round_ in range(MAX_TOOL_ROUNDS + 1):
            calls: list[ToolCall] = []
            offered = [ASK_TOOL] if round_ < MAX_TOOL_ROUNDS else None
            try:
                async with contextlib.aclosing(self._audio.stream(messages, offered)) as events:
                    async for event in self._with_deadline(events, turn):
                        if isinstance(event, ToolCall):
                            calls.append(event)
                        elif isinstance(event, Pcm):
                            for text in self._release(turn):
                                yield text
                            channel.put("pcm", event.data)
                        elif turn.spoke:
                            yield event.text
                        else:
                            turn.held.append(event.text)
                if not calls and not turn.spoke:
                    raise AudioError("the model answered with no audio")
            except AudioError as exc:
                logger.warning(f"audio turn failed: {exc}")
                if turn.spoke:  # mid-sentence: end quietly, as a failing brain does
                    turn.failed = True
                    return
                raise _Fallback(turn.answer) from None
            if not calls:
                return
            messages.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                        for c in calls
                    ],
                }
            )
            turn.held.clear()  # words said before a tool are not part of the answer
            for call in calls:
                turn.tool_ran = True
                result = await self._tool_result(call, channel, turn)
                if result is None:  # the inner brain failed: the apology was queued
                    turn.failed = True
                    yield self._apology(channel)
                    return
                turn.answer = result
                messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

    def _release(self, turn: _Turn) -> list[str]:
        """First audio: the held transcript is released and the latency recorded."""
        if turn.spoke:
            return []
        turn.spoke = True
        metrics.STAGE_SECONDS.labels(stage="audio_first_audio").observe(time.monotonic() - turn.started)
        held, turn.held = turn.held, []
        return held

    async def _with_deadline(self, events: AsyncIterator[Any], turn: _Turn) -> AsyncIterator[Any]:
        """``events``, with AGENT_AUDIO_TIMEOUT_S for the first audio or tool call of the request."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._settings.AGENT_AUDIO_TIMEOUT_S
        armed = not turn.spoke
        iterator = events.__aiter__()
        while True:
            try:
                remaining = max(0.0, deadline - loop.time()) if armed else None
                event = await asyncio.wait_for(iterator.__anext__(), timeout=remaining)
            except StopAsyncIteration:
                return
            except (asyncio.TimeoutError, TimeoutError):
                raise AudioError(f"no audio within {self._settings.AGENT_AUDIO_TIMEOUT_S}s") from None
            if isinstance(event, Pcm | ToolCall):
                armed = False
            yield event

    # ---- ask_assistant -------------------------------------------------------------------

    async def _tool_result(self, call: ToolCall, channel: TurnChannel, turn: _Turn) -> str | None:
        if call.name != ASK_TOOL_NAME:
            return f"Unknown tool {call.name}."
        try:
            question = str(json.loads(call.arguments).get("question") or "")
        except (ValueError, AttributeError):
            question = ""
        if not question.strip():
            return "No question was given."
        return await self._ask(question, channel, turn)

    async def _ask(self, question: str, channel: TurnChannel, turn: _Turn) -> str | None:
        """Run the regular brain; say the think line, then a progress line, while it works. None = failed."""
        s, lang = self._settings, self.language
        task = asyncio.ensure_future(
            ask_inner(self._brain, question, call_id=self._call_id, turn_id=turn.number, language=lang)
        )
        first = s.AGENT_ACK_AFTER_S if s.AGENT_ACK_AFTER_S > 0 else s.AGENT_FILLER_AFTER_S
        stages: list[tuple[float, Callable[[], Any]]] = []
        if first > 0:
            stages.append((first, lambda: self._fillers.think(lang)))
            if s.AGENT_PROGRESS_AFTER_S > 0:
                stages.append((first + s.AGENT_PROGRESS_AFTER_S, lambda: self._fillers.progress(lang)))
        loop = asyncio.get_running_loop()
        started = loop.time()
        try:
            while True:
                timed_out = not stages or stages[0][0] >= s.AGENT_BRAIN_TIMEOUT_S
                limit = s.AGENT_BRAIN_TIMEOUT_S if timed_out else stages[0][0]
                done, _ = await asyncio.wait({task}, timeout=max(0.0, started + limit - loop.time()))
                if done:
                    return task.result() or "I have no answer for that."
                if timed_out:
                    metrics.BRAIN_FAILURES.labels(kind="timeout").inc()
                    return None
                line = stages.pop(0)[1]()
                if line:
                    metrics.FILLERS.labels(kind=line.kind).inc()
                    channel.put("tts", str(line) + " ")
                    channel.put("tts", FlushSentinel())  # end the segment: the sentence tokenizer would hold it
        except Exception:  # noqa: BLE001 - the inner brain failing is a spoken apology, not a crash
            logger.exception("ask_assistant: the inner brain failed")
            metrics.BRAIN_FAILURES.labels(kind="error").inc()
            return None
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    def _apology(self, channel: TurnChannel) -> str:
        text = apology_for(self._settings, self.language)
        channel.put("tts", text)
        return text

    # ---- tts_node: play the queue -------------------------------------------------------

    def _claim(self) -> TurnChannel | None:
        while self._channels:
            channel = self._channels.popleft()
            if not channel.claimed:
                channel.claimed = True
                return channel
        return None

    async def tts_node(self, text: AsyncIterable[str], model_settings: Any) -> AsyncIterator[rtc.AudioFrame]:
        channel = self._claim()
        if channel is None:  # a greeting, an opening, a cascade call: plain TTS
            async for frame in super().tts_node(text, model_settings):
                yield frame
            return

        async def drain() -> None:
            async for _ in text:  # the transcript: its audio is on the queue already
                pass

        drainer = asyncio.ensure_future(drain())
        frames = FrameBuilder()
        item: tuple[str, Any] | None = None
        try:
            while True:
                kind, value = item or await channel.queue.get()
                item = None
                if kind == "end":
                    break
                if kind == "pcm":
                    for frame in frames.push(value):
                        yield frame
                    continue
                for frame in frames.flush():
                    yield frame
                segment = _Segment(channel, (kind, value))
                async for frame in super().tts_node(segment.texts(), model_settings):
                    yield frame
                item = segment.stopped_on
            for frame in frames.flush():
                yield frame
        finally:
            drainer.cancel()
            await asyncio.gather(drainer, return_exceptions=True)
            channel.end()  # whatever is still queued will not be played


class _Segment:
    """Consecutive ``tts`` items as one text stream for the TTS; the item that ends it is kept."""

    def __init__(self, channel: TurnChannel, first: tuple[str, Any]) -> None:
        self._channel = channel
        self._first: tuple[str, Any] | None = first
        self.stopped_on: tuple[str, Any] | None = None

    async def texts(self) -> AsyncIterator[Any]:
        item = self._first
        while item is not None and item[0] == "tts":
            yield item[1]
            item = await self._channel.queue.get()
        self.stopped_on = item


def build_audio_agent(
    settings: Settings, *, brain: Brain, call_id: str, ticker: Any = None
) -> tuple[AudioVoiceAgent, Callable[[], Coroutine[Any, Any, None]]]:
    """The agent for one call, and what closes its HTTP client with the call."""
    audio = build_audio_turn(settings)
    agent = AudioVoiceAgent(
        audio=audio, persona=shared_persona(settings), brain=brain, settings=settings, call_id=call_id, ticker=ticker
    )
    return agent, audio.aclose
