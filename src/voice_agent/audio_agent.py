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
    AudioError,
    AudioTurn,
    Pcm,
    ToolCall,
    build_audio_turn,
)
from voice_agent.audio_clips import ClipCache, clip_lines, frames_of, shared_clips
from voice_agent.audio_persona import PersonaCache, shared_persona
from voice_agent.audio_queue import FrameBuilder, Segment, TurnChannel, current_speech_handle
from voice_agent.brains import Brain, Turn, history_from_chat_items
from voice_agent.turn_log import TurnStats
from voice_agent.worker import VoiceAgent, apology_for

logger = logging.getLogger("voice_agent")

MAX_FAILURES = 3  # consecutive turns that failed before any audio: then the cascade for the call
MAX_TOOL_ROUNDS = 2
MAX_QUESTION_CHARS = 2000
ASK_TIMEOUT_MARGIN_S = 5.0
MAX_PROGRESS_REPEATS = 5


class _Fallback(Exception):
    """The turn failed before any audio. ``answer`` is the inner brain's reply when it already has one."""

    def __init__(self, answer: str | None = None) -> None:
        super().__init__("audio turn failed before audio")
        self.answer = answer


class _Turn:
    def __init__(self, number: int) -> None:
        self.number = number
        self.started = time.monotonic()
        self.spoke = False  # audio began at some point in the turn (the latency is observed once)
        self.said = False  # some text went to LiveKit: without any it never starts the tts_node
        self.tool_ran = False
        self.answer: str | None = None  # the inner brain's last answer
        self.result = ""  # the last tool result
        self.ask_ok = True  # the last ask_assistant got an answer
        self.failed = False  # ended with an apology or an error after audio began
        self.held: list[str] = []  # transcript not yet released: it is shown only once audio exists
        self.stats: Any = None  # TurnStats, set by llm_node


async def ask_inner(brain: Brain, question: str, *, call_id: str, turn_id: int, language: str | None) -> str:
    """The regular brain's answer to one question, as text: the same ``reply`` call the cascade makes."""
    stream = brain.reply([Turn("user", question)], call_id=call_id, turn_id=turn_id, language=language)
    return "".join([c async for c in stream if isinstance(c, str)]).strip()


class AudioVoiceAgent(VoiceAgent):
    def __init__(
        self,
        *,
        audio: AudioTurn,
        persona: PersonaCache,
        clips: ClipCache | None = None,
        ask_brain: Brain | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._audio = audio
        self._persona = persona
        self._clips = clips or ClipCache()  # empty: every fixed line is spoken by the TTS
        self._fixed_lines = set(clip_lines(self._settings))
        self._ask_brain = ask_brain or self._brain  # answers ask_assistant (its own token cap)
        self._failures = 0
        self._channels: deque[TurnChannel] = deque()
        self._words = (0.0, 0)  # (when, word count) of the latest user transcript: never the text

    def note_user_transcript(self, text: str) -> None:
        """Called for every transcript event: keeps how many words, for the turn log."""
        self._words = (time.monotonic(), len(text.split()))

    def _user_words_since(self, since: float) -> int:
        when, count = self._words
        return count if when >= since else 0

    # ---- llm_node: run the turn, yield the transcript ----------------------------------

    async def llm_node(self, chat_ctx: Any, tools: Any, model_settings: Any) -> AsyncIterator[Any]:
        while self._channels:  # a channel nobody played (its speech never started) is stale
            stale = self._channels.popleft()
            stale.end()
            if stale.stats is not None:
                stale.stats.tts_expected = False
                stale.stats.emit_when_ready()
        if self._failures >= MAX_FAILURES:  # the audio path keeps failing: the cascade, for good
            metrics.AUDIO_TURNS.labels(outcome="fallback").inc()
            async for chunk in super().llm_node(chat_ctx, tools, model_settings):
                yield chunk
            return
        # Registered before the first await: LiveKit starts this speech's tts_node after the llm
        # task, and the tts_node finds the channel by the speech handle both tasks share.
        channel = TurnChannel(current_speech_handle())
        self._channels.append(channel)
        self._turn_id += 1
        turn = _Turn(self._turn_id)
        stats = channel.stats = turn.stats = TurnStats(
            call_id=self._call_id, turn_id=self._turn_id, handle=channel.handle
        )
        stats.user_words = self._user_words_since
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
                if not channel.claimed:
                    stats.tts_expected = False  # no tts_node will come to finish the line
            stats.fell_back = fallback is not None
            stats.mode = "fallback" if stats.fell_back else "audio"
            stats.failed = turn.failed or not completed
            stats.llm_done = True
            stats.emit_when_ready()

    async def _answer_by_text(
        self, fallback: _Fallback, chat_ctx: Any, tools: Any, model_settings: Any, channel: TurnChannel
    ) -> AsyncIterator[str]:
        """The text brain's answer (the cascade turn) or the answer the inner brain already gave, spoken by TTS."""
        if fallback.answer:
            channel.put("tts", fallback.answer)
            yield fallback.answer
            return
        self._turn_id -= 1  # the cascade numbers its own turn
        self._log_cascade_turn = False  # this turn's line says mode=fallback
        try:
            async for chunk in super().llm_node(chat_ctx, tools, model_settings):
                channel.put("tts", chunk)
                if not isinstance(chunk, FlushSentinel):
                    yield chunk
        finally:
            self._log_cascade_turn = True

    def _messages(self, history: list[Turn]) -> list[dict[str, Any]]:
        return [{"role": "system", "content": self._persona.prompt()}] + [
            {"role": t.role, "content": t.text} for t in history
        ]

    async def _run(self, history: list[Turn], channel: TurnChannel, turn: _Turn) -> AsyncGenerator[str, None]:
        """Yield the transcript while queueing the audio. Raises ``_Fallback`` when a round has no audio."""
        messages = self._messages(history)
        for round_ in range(MAX_TOOL_ROUNDS + 1):
            calls: list[ToolCall] = []
            round_audio = False  # audio per ROUND: a preamble before a tool says nothing about the answer
            offered = [ASK_TOOL] if round_ < MAX_TOOL_ROUNDS else None
            try:
                async with contextlib.aclosing(self._audio.stream(messages, offered)) as events:
                    async for event in self._with_deadline(events):
                        if isinstance(event, ToolCall):
                            calls.append(event)
                        elif isinstance(event, Pcm):
                            if not round_audio:
                                round_audio = True
                                for text in self._release(turn):
                                    turn.said = True
                                    yield text
                            turn.stats.received(event.data)
                            channel.put("pcm", event.data)
                        elif round_audio:
                            turn.said = True
                            yield event.text
                        else:
                            turn.held.append(event.text)
                if not calls and not round_audio:
                    raise AudioError("the model answered with no audio")
            except AudioError as exc:
                logger.warning(f"audio turn failed: {exc}")
                if round_audio:  # mid-sentence: end quietly, as a failing brain does
                    turn.failed = True
                    return
                # No audio from this round: the cascade, or the inner brain's answer when it has one.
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
            turn.stats.rounds += 1
            turn.held.clear()  # words said before a tool are not part of the answer
            for call in calls:
                turn.tool_ran = True
                async with contextlib.aclosing(self._tool_result(call, channel, turn)) as lines:
                    async for line in lines:
                        turn.said = True
                        yield line
                if not turn.ask_ok:  # the inner brain failed: the apology is queued and said
                    turn.failed = True
                    return
                messages.append({"role": "tool", "tool_call_id": call.id, "content": turn.result})

    def _release(self, turn: _Turn) -> list[str]:
        """A round's first audio: the held transcript is released (a space if there is none, so
        LiveKit still starts the tts_node) and the turn's first-audio latency recorded."""
        if not turn.spoke:
            turn.spoke = True
            metrics.STAGE_SECONDS.labels(stage="audio_first_audio").observe(time.monotonic() - turn.started)
            turn.stats.first_audio()
        held, turn.held = turn.held, []
        return held or ([] if turn.said else [" "])

    async def _with_deadline(self, events: AsyncIterator[Any]) -> AsyncIterator[Any]:
        """``events``, with AGENT_AUDIO_TIMEOUT_S for the first audio or tool call of the request."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._settings.AGENT_AUDIO_TIMEOUT_S
        armed = True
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

    async def _tool_result(self, call: ToolCall, channel: TurnChannel, turn: _Turn) -> AsyncGenerator[str, None]:
        """Run one tool call: sets ``turn.result`` (and ``turn.ask_ok``), yields the filler lines said meanwhile."""
        turn.ask_ok = True
        if call.name != ASK_TOOL_NAME:
            turn.result = f"Unknown tool {call.name}."
            return
        try:
            question = str(json.loads(call.arguments).get("question") or "").strip()
        except (ValueError, AttributeError):
            question = ""
        if not question:
            turn.result = "No question was given."
            return
        async with contextlib.aclosing(self._ask(question[:MAX_QUESTION_CHARS], channel, turn)) as lines:
            async for line in lines:
                yield line

    async def _ask(self, question: str, channel: TurnChannel, turn: _Turn) -> AsyncGenerator[str, None]:
        """Run the regular brain, saying the think line and then a progress line while it works.

        Each line is queued for TTS and also yielded as text, as the cascade does, so LiveKit's
        transcript matches the audio. On failure ``turn.ask_ok`` is False and the apology is yielded.
        """
        s, lang = self._settings, self.language
        task = asyncio.ensure_future(
            ask_inner(self._ask_brain, question, call_id=self._call_id, turn_id=turn.number, language=lang)
        )
        first = s.AGENT_ACK_AFTER_S if s.AGENT_ACK_AFTER_S > 0 else s.AGENT_FILLER_AFTER_S
        every = s.AGENT_AUDIO_PROGRESS_EVERY_S
        timeout = s.AGENT_AUDIO_ASK_TIMEOUT_S  # not AGENT_BRAIN_TIMEOUT_S: a crew request outlasts a chat reply
        # (when, line, is_progress): the think line, a progress line, then progress lines every ``every`` seconds
        stages: list[tuple[float, Callable[[], Any], bool]] = []
        progress_said = 0
        if first > 0:
            stages.append((first, lambda: self._fillers.think(lang), False))
            if s.AGENT_PROGRESS_AFTER_S > 0:
                stages.append((first + s.AGENT_PROGRESS_AFTER_S, lambda: self._fillers.progress(lang), True))
        loop = asyncio.get_running_loop()
        started = loop.time()
        try:
            while True:
                timed_out = not stages or stages[0][0] >= timeout
                limit = timeout if timed_out else stages[0][0]
                done, _ = await asyncio.wait({task}, timeout=max(0.0, started + limit - loop.time()))
                if done:  # the answer is here: no further line is queued
                    turn.result = task.result() or "I have no answer for that."
                    turn.answer = turn.result
                    return
                if timed_out:
                    metrics.BRAIN_FAILURES.labels(kind="timeout").inc()
                    raise TimeoutError
                at, pick, is_progress = stages.pop(0)
                if is_progress and every > 0:  # the progress line again, a rotated phrase, a while later
                    stages.append((at + every, pick, True))
                # A repeat never queues behind lines still unspoken, and there are only so many: the answer
                # must not wait behind a pile of "still checking".
                if (
                    is_progress
                    and progress_said > 0
                    and (progress_said > MAX_PROGRESS_REPEATS or not channel.queue.empty())
                ):
                    continue
                line = pick()
                if line:
                    progress_said += is_progress
                    metrics.FILLERS.labels(kind=line.kind).inc()
                    channel.put("tts", str(line) + " ")
                    channel.put("tts", FlushSentinel())  # end that line: the TTS speaks it now
                    yield str(line) + " "
        except Exception as exc:  # noqa: BLE001 - the inner brain failing is a spoken apology, not a crash
            if not isinstance(exc, TimeoutError):
                logger.exception("ask_assistant: the inner brain failed")
                metrics.BRAIN_FAILURES.labels(kind="error").inc()
            turn.ask_ok = False
            text = apology_for(s, lang)
            channel.put("tts", text)
            yield text
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    # ---- tts_node: play the queue -------------------------------------------------------

    def _claim(self) -> TurnChannel | None:
        """This speech's channel. With a known speech a ``say`` finds none (plain TTS) and never takes a turn's."""
        handle = current_speech_handle()
        for channel in self._channels:
            if not channel.claimed and (handle is None or channel.handle is handle):
                channel.claimed = True
                self._channels.remove(channel)
                return channel
        return None

    def _clip_for(self, value: Any) -> bytes | None:
        if not isinstance(value, str):
            return None
        s = self._settings
        return self._clips.get(s.AGENT_AUDIO_MODEL, s.AGENT_AUDIO_VOICE, value)

    async def tts_node(self, text: AsyncIterable[str], model_settings: Any) -> AsyncIterator[rtc.AudioFrame]:
        channel = self._claim()
        if channel is None:  # a greeting, an opening, a cascade call: plain TTS
            async for frame in super().tts_node(text, model_settings):
                yield frame
            return
        stats = channel.stats
        try:
            async with contextlib.aclosing(self._play(channel, text, model_settings)) as frames:
                async for frame in frames:
                    if stats is not None:
                        stats.played(frame.duration)  # frames handed to LiveKit, whatever voice made them
                    yield frame
        finally:
            if stats is not None:
                stats.tts_done = True
                stats.emit_when_ready()

    async def _play(
        self, channel: TurnChannel, text: AsyncIterable[str], model_settings: Any
    ) -> AsyncGenerator[Any, None]:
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
                if isinstance(value, FlushSentinel):
                    continue  # a line's end with nothing before it
                for frame in frames.flush():
                    yield frame
                clip = self._clip_for(value)
                if clip is not None:  # a fixed line: the audio model's own voice, not the TTS's
                    metrics.AUDIO_CLIPS.labels(source="cached").inc()
                    async for frame in frames_of(clip):
                        yield frame
                    continue
                if isinstance(value, str) and value.strip() in self._fixed_lines:
                    metrics.AUDIO_CLIPS.labels(source="tts").inc()  # no clip rendered yet
                segment = Segment(channel, (kind, value))
                async for frame in super().tts_node(segment.texts(), model_settings):
                    yield frame
                item = segment.stopped_on
            for frame in frames.flush():
                yield frame
        finally:
            drainer.cancel()
            await asyncio.gather(drainer, return_exceptions=True)
            channel.end()  # whatever is still queued will not be played


def build_audio_agent(
    settings: Settings, *, brain: Brain, call_id: str, ticker: Any = None
) -> tuple[AudioVoiceAgent, Callable[[], Coroutine[Any, Any, None]]]:
    """The agent for one call, and what closes its HTTP client with the call."""
    audio = build_audio_turn(settings)
    # The same brain and client with the larger cap for ask_assistant answers (a list can be long).
    with_cap = getattr(brain, "with_max_tokens", None)
    ask_brain = with_cap(settings.AGENT_AUDIO_ASK_MAX_TOKENS) if with_cap is not None else brain
    # A NATS brain times its own request out after AGENT_BRAIN_TIMEOUT_S: the ask gets the ask timeout (plus
    # a margin, so _ask's own deadline, with its metric and apology, is the one that fires).
    with_timeout = getattr(brain, "with_timeout", None)
    if with_timeout is not None:
        ask_brain = with_timeout(settings.AGENT_AUDIO_ASK_TIMEOUT_S + ASK_TIMEOUT_MARGIN_S)
    agent = AudioVoiceAgent(
        audio=audio,
        persona=shared_persona(settings),
        clips=shared_clips(),
        ask_brain=ask_brain,
        brain=brain,
        settings=settings,
        call_id=call_id,
        ticker=ticker,
    )
    return agent, audio.aclose
