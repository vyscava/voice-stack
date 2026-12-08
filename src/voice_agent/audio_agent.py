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
from voice_agent.audio_late import (
    STILL_RUNNING,
    LateAnswer,
    MissedAnswers,
    allowed_callers,
    display_caller,
    log_state,
    same_question,
    shared_missed,
)
from voice_agent.audio_persona import PersonaCache, shared_persona
from voice_agent.audio_queue import FrameBuilder, Segment, TurnChannel, current_speech_handle
from voice_agent.brains import Brain, Turn, history_from_chat_items
from voice_agent.sessions import ASSERTED
from voice_agent.turn_log import TurnStats
from voice_agent.worker import VoiceAgent, apology_for

logger = logging.getLogger("voice_agent")

MAX_FAILURES = 3  # consecutive turns that failed before any audio: then the cascade for the call
MAX_TOOL_ROUNDS = 2
MAX_QUESTION_CHARS = 2000
ASK_TIMEOUT_MARGIN_S = 5.0
MAX_PROGRESS_REPEATS = 5
DELIVERY_IDLE_WAIT_S = 15.0  # a late answer waits at most this long for the line to go quiet
MAX_DELIVERY_TRIES = 3  # delivery turns that were interrupted or failed before a late answer is given up
MAX_CONCURRENT_ASKS = 3  # asks in flight at once (the one in the turn and those in the background)
LATE_ID = "late_answer_{n}"

# Tool results the talking model reads (never spoken as they are): it says the gist in its own voice.
PENDING_RESULT = (
    "This is taking longer than usual. The request is still running in the background and its answer will "
    "come back to you on its own as soon as it is ready. Tell the caller that in one short sentence (say who "
    "is working on it if you know), and do not call ask_assistant again for it."
)
REPEAT_RESULT = (
    'That request is already running ("{question}"); its answer will come back to you on its own as soon as '
    "it is ready. Tell the caller that in one short sentence; do not call ask_assistant again for it."
)
BUSY_RESULT = (
    "Several requests are already running and this one cannot start until one of them is back. Tell the caller "
    "that in one short sentence and offer to ask again in a moment."
)


class _Fallback(Exception):
    """The turn failed before any audio. ``answer`` is the inner brain's reply when it already has one."""

    def __init__(self, answer: str | None = None) -> None:
        super().__init__("audio turn failed before audio")
        self.answer = answer


class _Ask:
    """One ask_assistant request in flight: in its turn, or in the background after the ask timeout."""

    def __init__(self, question: str, session_id: str, ask_no: int) -> None:
        self.question = question
        self.ask_no = ask_no  # numbers its late_answer log lines
        self.session_id = session_id  # the call id the inner brain keys its session on
        self.task: asyncio.Future[str] | None = None
        self.watcher: asyncio.Task[None] | None = None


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
        self.late: list[LateAnswer] = []  # late answers this turn tells (a tool round the model reads)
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
        missed: MissedAnswers | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._audio = audio
        self._persona = persona
        self._clips = clips or ClipCache()  # empty: every fixed line is spoken by the TTS
        self._fixed_lines = set(clip_lines(self._settings))
        self._ask_brain = ask_brain or self._brain  # answers ask_assistant (its own token cap)
        self._failures = 0
        self._asks: list[_Ask] = []  # in flight; each on its own inner-brain session when they overlap
        self._ask_count = 0
        self._late: list[LateAnswer] = []  # waiting to be told, only by a delivery turn this agent starts
        self._missed = missed or shared_missed()
        self._caller = ""  # the SIP number: whose missed answers are kept and told on the next call
        self._late_count = 0
        self._delivery: asyncio.Task[None] | None = None
        self._delivery_handle: Any = None  # the speech of the delivery turn in progress
        self._delivery_spoke = False  # that turn's audio reached the end
        self._delivery_items: list[LateAnswer] | None = None  # what that turn told (None: it never ran)
        self._closed = False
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
        handle = current_speech_handle()
        # Late answers ride only on the turn this agent started for them, never on a caller's turn: a model
        # answering the caller's new question would leave them unsaid (the delivery loop drops them once said).
        delivering = handle is not None and handle is self._delivery_handle
        if self._failures >= MAX_FAILURES:  # the audio path keeps failing: the cascade, for good
            if delivering:  # the cascade cannot read a late answer: it would replay its last reply instead
                return
            metrics.AUDIO_TURNS.labels(outcome="fallback").inc()
            async for chunk in super().llm_node(chat_ctx, tools, model_settings):
                yield chunk
            return
        # Registered before the first await: LiveKit starts this speech's tts_node after the llm
        # task, and the tts_node finds the channel by the speech handle both tasks share.
        channel = TurnChannel(handle)
        self._channels.append(channel)
        self._turn_id += 1
        turn = _Turn(self._turn_id)
        stats = channel.stats = turn.stats = TurnStats(
            call_id=self._call_id, turn_id=self._turn_id, handle=channel.handle
        )
        stats.user_words = self._user_words_since
        history = history_from_chat_items(chat_ctx.items, strip_prefixes=self._fillers.phrases())
        turn.late = list(self._late) if delivering else []
        if delivering:  # exactly what this turn tells: an answer landing after this point waits for the next
            self._delivery_items = turn.late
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
                if not delivering:  # a delivery turn ends quiet instead: the text brain would replay its last reply
                    async for text in self._answer_by_text(fallback, chat_ctx, tools, model_settings, channel):
                        yield text
            completed = True
            if delivering and fallback is None and not turn.failed and turn.spoke:
                self._delivery_spoke = True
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

    def _late_messages(self, late: list[LateAnswer]) -> list[dict[str, Any]]:
        """Late answers as the tool round they finish: the model reads them as its own ask's result."""
        messages: list[dict[str, Any]] = []
        for item in late:
            question, result = item.question, item.result
            self._late_count += 1
            call_id = LATE_ID.format(n=self._late_count)
            arguments = json.dumps({"question": question})
            messages.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": call_id, "type": "function", "function": {"name": ASK_TOOL_NAME, "arguments": arguments}}
                    ],
                }
            )
            messages.append({"role": "tool", "tool_call_id": call_id, "content": result})
        return messages

    def _messages(self, history: list[Turn]) -> list[dict[str, Any]]:
        system = self._persona.prompt()
        self_model = self._settings.AGENT_AUDIO_SELF_MODEL.strip()
        if self_model:  # who is who: the persona is generated by the inner brain and may describe itself
            system = f"{system}\n\n{self_model}"
        return [{"role": "system", "content": system}] + [{"role": t.role, "content": t.text} for t in history]

    async def _run(self, history: list[Turn], channel: TurnChannel, turn: _Turn) -> AsyncGenerator[str, None]:
        """Yield the transcript while queueing the audio. Raises ``_Fallback`` when a round has no audio."""
        messages = self._messages(history) + self._late_messages(turn.late)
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
        running = next((a for a in self._asks if same_question(a.question, question)), None)
        if running is not None:  # the same question again: it joins the request already out
            metrics.BACKGROUND_ASKS.labels(outcome="repeat").inc()
            turn.result = REPEAT_RESULT.format(question=running.question[:200])
            return
        if len(self._asks) >= MAX_CONCURRENT_ASKS:
            metrics.BACKGROUND_ASKS.labels(outcome="busy").inc()
            turn.result = BUSY_RESULT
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
        # The call's own session while it is free (the inner brain keeps the conversation); an ask that overlaps
        # another gets a session of its own, since the inner brain runs one request per session at a time.
        self._ask_count += 1
        session = self.sessions.request()
        free = all(a.session_id != session for a in self._asks)
        entry = _Ask(question, session if free else f"{session}-a{self._ask_count}", self._ask_count)
        task = entry.task = asyncio.ensure_future(
            ask_inner(self._ask_brain, question, call_id=entry.session_id, turn_id=turn.number, language=lang)
        )
        self._asks.append(entry)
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
        detached = False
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
                    if self._can_background():
                        # Not abandoned: the request goes on (the inner brain may be waiting on a crew agent)
                        # and its answer is told later. No further line is said for this ask.
                        detached = True
                        self._start_background(entry, started + s.AGENT_AUDIO_ASK_BACKGROUND_S)
                        turn.result = PENDING_RESULT
                        return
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
            if not detached:
                with contextlib.suppress(ValueError):
                    self._asks.remove(entry)
                if not task.done():
                    task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    # ---- background asks -----------------------------------------------------------------

    def _can_background(self) -> bool:
        s = self._settings
        return not self._closed and s.AGENT_AUDIO_ASK_BACKGROUND_S > s.AGENT_AUDIO_ASK_TIMEOUT_S

    def _start_background(self, entry: _Ask, deadline: float) -> None:
        metrics.BACKGROUND_ASKS.labels(outcome="started").inc()
        entry.watcher = asyncio.ensure_future(self._watch(entry, deadline))

    async def _watch(self, background: _Ask, deadline: float) -> None:
        """Wait for a background ask, then queue its answer (or why there is none) and get it told."""
        loop = asyncio.get_running_loop()
        task = background.task
        assert task is not None
        item = LateAnswer(background.question, ask_no=background.ask_no)
        outcome = "answered"
        try:
            done, _ = await asyncio.wait({task}, timeout=max(0.0, deadline - loop.time()))
            if not done:
                outcome, item.why = "expired", "it took too long"
            elif task.exception() is not None:
                logger.warning(f"ask_assistant: the background request failed: {type(task.exception()).__name__}")
                outcome, item.why = "failed", "the assistant hit an error"
            else:
                item.answer = task.result() or "I have no answer for that."
        except asyncio.CancelledError:
            outcome = "cancelled"
            raise
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            with contextlib.suppress(ValueError):
                self._asks.remove(background)
            metrics.BACKGROUND_ASKS.labels(outcome=outcome).inc()
        log_state(self._call_id, item, "returned")
        if self._closed:  # the call ended meanwhile: the caller hears it on the next call
            self._keep_missed(item)
            return
        self._late.append(item)
        self._start_delivery()

    def _start_delivery(self) -> None:
        if not self._closed and (self._delivery is None or self._delivery.done()):
            self._delivery = asyncio.ensure_future(self._deliver())

    def _keep_missed(self, item: LateAnswer) -> None:
        log_state(self._call_id, item, "missed")
        item.missed, item.tries = True, 0
        self._missed.keep(self._caller, item)

    @staticmethod
    def _outcome_at_hangup(ask: _Ask) -> LateAnswer:
        """A background ask at hangup: its answer if the request just finished (its watcher not yet run)."""
        item = LateAnswer(ask.question, ask_no=ask.ask_no, why=STILL_RUNNING)
        task = ask.task
        if task is not None and task.done() and not task.cancelled():
            if task.exception() is None:
                item.answer, item.why = task.result() or "I have no answer for that.", None
            else:
                item.why = "the assistant hit an error"
        return item

    def start_missed(self, caller: str) -> None:
        """At the start of a call: remember the caller, and tell what they missed on their last call."""
        ttl = self._settings.AGENT_AUDIO_MISSED_TTL_S
        listed = allowed_callers(self._settings.AGENT_AUDIO_MISSED_CALLERS)
        allowed = ttl > 0 and (caller.startswith(ASSERTED) or caller in listed)
        # Only a verified caller (asserted by our token, or a listed trunk/number set by the SIP server)
        # has missed answers kept or told: a number alone is a claim anyone can make.
        self._caller = caller if allowed else ""
        logger.info(f"missed_answers call_id={self._call_id} caller={display_caller(caller)} allowed={allowed}")
        if not allowed:
            return
        for item in self._missed.take(caller, ttl_s=ttl):
            log_state(self._call_id, item, "restored")
            self._late.append(item)
        if self._late:
            self._start_delivery()

    async def _deliver(self) -> None:
        """Start a turn of our own for the late answers once the line is quiet, until they are said.

        A late answer is dropped only when its delivery turn's audio played to the end; an interrupted or failed
        delivery leaves it queued for the next try, up to MAX_DELIVERY_TRIES.
        """
        try:
            session = self.session
        except RuntimeError:  # the agent is no longer running: the call is over
            return
        loop = asyncio.get_running_loop()
        while self._late and not self._closed:
            if self._failures >= MAX_FAILURES:  # the call is on the cascade, which cannot tell them: next call
                for item in self._late:
                    self._keep_missed(item)
                self._late.clear()
                return
            until = loop.time() + DELIVERY_IDLE_WAIT_S
            while loop.time() < until and (
                session.user_state == "speaking" or session.agent_state in ("speaking", "thinking")
            ):
                await asyncio.sleep(0.25)
            # After the wait the reply is started anyway: LiveKit queues it behind the speech in progress.
            if not self._late or self._closed:
                return
            self._delivery_spoke, self._delivery_items = False, None
            try:
                handle = session.generate_reply()
            except RuntimeError:  # the session closed during the wait
                return
            self._delivery_handle = handle  # set before the turn's llm_node can run: no await in between
            try:
                await handle.wait_for_playout()
            finally:
                self._delivery_handle = None
            told = self._delivery_spoke and not handle.interrupted
            # The items the turn told, not those queued when it was asked for: one landing in between was not said.
            batch = self._delivery_items if self._delivery_items is not None else list(self._late)
            for item in batch:
                if item not in self._late:
                    continue
                if told:
                    self._late.remove(item)
                    log_state(self._call_id, item, "played")
                    continue
                item.tries += 1
                if item.tries >= MAX_DELIVERY_TRIES:  # kept for the next call rather than lost
                    self._late.remove(item)
                    log_state(self._call_id, item, "undelivered")
                    self._keep_missed(item)

    async def aclose(self) -> None:
        """The call is over: a background ask and a pending delivery stop here."""
        self._closed = True
        for item in self._late:  # returned but never said
            self._keep_missed(item)
        self._late.clear()
        for ask in self._asks:  # in the background: cancelled, and the caller is told next time
            if ask.watcher is not None:
                self._keep_missed(self._outcome_at_hangup(ask))
        tasks = [t for t in (self._delivery, *(a.watcher for a in self._asks)) if t]
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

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
    # a margin, so _ask's own deadline, with its metric and apology, is the one that fires); with the
    # background on, the background deadline is the longest an ask's request may run.
    with_timeout = getattr(brain, "with_timeout", None)
    if with_timeout is not None:
        longest = max(settings.AGENT_AUDIO_ASK_TIMEOUT_S, settings.AGENT_AUDIO_ASK_BACKGROUND_S)
        ask_brain = with_timeout(longest + ASK_TIMEOUT_MARGIN_S)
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

    async def close() -> None:
        try:
            await agent.aclose()
        finally:
            await audio.aclose()

    return agent, close
