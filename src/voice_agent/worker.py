"""The LiveKit worker: one voice session per call.

Two things here are easy to get wrong and silently break every call:

* **A placeholder LLM is required.** LiveKit skips the reply step entirely when
  the session has no LLM, even when ``llm_node`` is overridden. Ours is never
  called; the brain answers instead.
* **ASR must detect the language.** The OpenAI STT plugin sends ``language=en``
  by default, which forces Portuguese speech into English nonsense.
"""

from __future__ import annotations

import asyncio
import logging
import re
import threading
import time
from collections.abc import AsyncIterable, AsyncIterator
from typing import Any

from livekit import rtc
from livekit.agents import (
    Agent,
    AgentSession,
    FlushSentinel,
    JobContext,
    JobExecutorType,
    StopResponse,
    WorkerOptions,
    llm,
    stt,
)
from livekit.agents.voice import room_io
from livekit.agents.voice.background_audio import BackgroundAudioPlayer
from livekit.plugins import openai, silero

from core.settings import Settings, get_settings
from voice_agent import metrics
from voice_agent.audio_brain import check_audio_settings, check_openrouter_url, inner_settings
from voice_agent.audio_clips import ensure_clips, say_fixed, say_greeting, shared_clips
from voice_agent.brains import Brain, ToolProgress, build_brain, history_from_chat_items
from voice_agent.denoise import SAMPLE_RATE as DENOISE_RATE
from voice_agent.denoise import DeepFilter, DenoisedAudioInput, noise_filter_mode, start_filter_build
from voice_agent.fallback_stt import FallbackBatchSTT
from voice_agent.fillers import Filler, FillerPicker, parse_phrases
from voice_agent.hosted_stt import HostedSTT, parse_keyterms
from voice_agent.outbound_job import outbound_from_metadata, run_outbound
from voice_agent.policy import guarded, preemptive_generation_allowed, voice_for_language, with_fillers, with_progress
from voice_agent.sessions import CallSession, asserted_caller, call_session, is_reset_phrase
from voice_agent.stream_audio import stream_url
from voice_agent.stream_stt import AsrStreamSTT
from voice_agent.ticks import BackgroundTicker, NullTicker, Ticker
from voice_agent.turn_log import BargeInLog, log_cascade_turn

# Never contacted: llm_node is overridden. Port 9 is discard.
_PLACEHOLDER_LLM_URL = "http://127.0.0.1:9/v1"

logger = logging.getLogger("voice_agent")

_vad_lock = threading.Lock()
_vad: Any = None


def shared_vad() -> Any:
    """Silero VAD, loaded once per process and shared by every call."""
    global _vad
    with _vad_lock:
        if _vad is None:
            _vad = silero.VAD.load()
        return _vad


def turn_handling(settings: Settings) -> dict[str, Any]:
    return {
        "turn_detection": "vad",
        "endpointing": {
            "min_delay": settings.AGENT_MIN_ENDPOINTING_DELAY_S,
            "max_delay": settings.AGENT_MAX_ENDPOINTING_DELAY_S,
        },
        # VAD-based: adaptive interruption is a hosted feature. Words heard while
        # uninterruptible speech plays (an outbound call's opening) are kept, not
        # discarded, so they become the caller's first turn once it ends.
        "interruption": {
            "mode": "vad",
            "discard_audio_if_uninterruptible": False,
            "min_duration": settings.AGENT_INTERRUPT_MIN_DURATION_S,
            "min_words": settings.AGENT_INTERRUPT_MIN_WORDS,
            "resume_false_interruption": settings.AGENT_RESUME_FALSE_INTERRUPTION,
            "false_interruption_timeout": settings.AGENT_FALSE_INTERRUPTION_TIMEOUT_S,
        },
        # Background speech never goes silent; cap the turn so it still ends.
        "user_turn_limit": {"max_duration": settings.AGENT_MAX_USER_TURN_S},
        # Off by default: it calls the brain speculatively before the turn is
        # final and cancels if the transcript moves on. Every discarded call
        # costs a real request, and a NATS peer would receive the duplicates,
        # so the nats brain never gets it whatever the setting says.
        "preemptive_generation": {
            "enabled": preemptive_generation_allowed(settings.AGENT_PREEMPTIVE_GENERATION, settings.AGENT_BRAIN)
        },
    }


def stt_mode(settings: Settings) -> str:
    mode = settings.AGENT_STT_MODE.strip().lower()
    if mode not in ("batch", "stream"):
        raise ValueError(f"unknown AGENT_STT_MODE {settings.AGENT_STT_MODE!r}: expected 'batch' or 'stream'")
    return mode


def _openai_stt(base_url: str) -> openai.STT:
    return openai.STT(base_url=base_url.rstrip("/") + "/v1", api_key="unused", model="whisper-1", detect_language=True)


def speech_provider(raw: str, name: str) -> str:
    value = raw.strip().lower()
    if value not in ("local", "openrouter"):
        raise ValueError(f"unknown {name} {raw!r}: expected 'local' or 'openrouter'")
    return value


# Local (Kokoro-style) voice names: "af_heart", "bf_isabella", "pf_dora". A hosted model
# offers its own voices, so one of these with hosted TTS would fail every utterance.
_LOCAL_VOICE = re.compile(r"^[a-z]{2}_[a-z]+$")


def check_hosted_speech(settings: Settings) -> None:
    """Fail at startup on a hosted setup that would fail, or go silent, mid-call."""
    stt_hosted = speech_provider(settings.AGENT_STT_PROVIDER, "AGENT_STT_PROVIDER") == "openrouter"
    tts_hosted = speech_provider(settings.AGENT_TTS_PROVIDER, "AGENT_TTS_PROVIDER") == "openrouter"
    if stt_hosted or tts_hosted:
        _hosted_key(settings)
        check_openrouter_url(settings)
    if tts_hosted and _LOCAL_VOICE.fullmatch(settings.AGENT_VOICE_EN.strip()):
        raise ValueError(
            f"AGENT_VOICE_EN={settings.AGENT_VOICE_EN!r} is a local voice; with AGENT_TTS_PROVIDER=openrouter "
            "set a voice the hosted model offers"
        )
    if stt_hosted:
        logger.info("hosted STT: batch per segment (AGENT_STT_MODE is not used); no language detection")


def voice_switching(settings: Settings) -> tuple[str, str]:
    """The (en, pt) voices a detected language may switch between.

    Hosted TTS keeps one voice: a hosted model may have no Portuguese voice, and a
    wrong one would only fail when a Portuguese turn arrives. Hosted STT reports no
    language, so it never switches either way.
    """
    if speech_provider(settings.AGENT_TTS_PROVIDER, "AGENT_TTS_PROVIDER") == "openrouter":
        return settings.AGENT_VOICE_EN, settings.AGENT_VOICE_EN
    return settings.AGENT_VOICE_EN, settings.AGENT_VOICE_PT


def _hosted_key(settings: Settings) -> str:
    key = settings.AGENT_OPENROUTER_API_KEY.get_secret_value().strip()
    if not key:
        raise ValueError("AGENT_OPENROUTER_API_KEY is required for a hosted (openrouter) STT or TTS provider")
    return key


def _hosted_stt(settings: Settings) -> HostedSTT:
    return HostedSTT(
        base_url=settings.AGENT_OPENROUTER_BASE_URL,
        api_key=_hosted_key(settings),
        model=settings.AGENT_STT_MODEL,
        keyterms=parse_keyterms(settings.AGENT_STT_KEYTERMS),
    )


def build_tts(settings: Settings) -> openai.TTS:
    if speech_provider(settings.AGENT_TTS_PROVIDER, "AGENT_TTS_PROVIDER") == "openrouter":
        # 24 kHz 16-bit PCM, the same format the local service returns (checked per model).
        return openai.TTS(
            base_url=settings.AGENT_OPENROUTER_BASE_URL.rstrip("/"),
            api_key=_hosted_key(settings),
            model=settings.AGENT_TTS_MODEL,
            voice=settings.AGENT_VOICE_EN,
            response_format="pcm",
        )
    return openai.TTS(
        base_url=settings.AGENT_TTS_URL.rstrip("/") + "/v1",
        api_key="unused",
        model="tts-1",
        voice=settings.AGENT_VOICE_EN,
        response_format="pcm",
    )


def build_batch_stt(settings: Settings) -> stt.STT[Any]:
    """AGENT_ASR_URL alone, or AGENT_ASR_PRIMARY_URL first with AGENT_ASR_URL as its fallback."""
    batch = _openai_stt(settings.AGENT_ASR_URL)
    primary_url = settings.AGENT_ASR_PRIMARY_URL.strip()
    if not primary_url:
        return batch
    return FallbackBatchSTT(
        primary=_openai_stt(primary_url),
        fallback=batch,
        primary_timeout_s=settings.AGENT_ASR_PRIMARY_TIMEOUT_S,
        cooldown_s=settings.AGENT_ASR_PRIMARY_COOLDOWN_S,
    )


def build_stt(settings: Settings, *, vad: Any) -> stt.STT[Any]:
    """Batch (one request per VAD segment) or streaming with batch as its fallback.

    Built per call: a streaming fallback lasts for the rest of that call only.
    """
    batch = build_batch_stt(settings)
    if speech_provider(settings.AGENT_STT_PROVIDER, "AGENT_STT_PROVIDER") == "openrouter":
        # Hosted STT is batch only: the hosted model first, the local ASR as its fallback.
        return FallbackBatchSTT(
            primary=_hosted_stt(settings),
            fallback=batch,
            primary_timeout_s=settings.AGENT_ASR_PRIMARY_TIMEOUT_S,
            cooldown_s=settings.AGENT_ASR_PRIMARY_COOLDOWN_S,
        )
    if stt_mode(settings) == "batch":
        return batch
    url = stream_url(settings.AGENT_ASR_URL, settings.AGENT_ASR_STREAM_URL)
    return AsrStreamSTT(url=url, batch=batch, vad=vad, final_timeout_s=settings.AGENT_ASR_STREAM_FINAL_TIMEOUT_S)


def build_session(settings: Settings, *, vad: Any) -> AgentSession[Any]:
    return AgentSession(
        stt=build_stt(settings, vad=vad),
        tts=build_tts(settings),
        llm=openai.LLM(base_url=_PLACEHOLDER_LLM_URL, api_key="unused", model="placeholder"),
        vad=vad,
        turn_handling=turn_handling(settings),  # type: ignore[arg-type]
    )


def build_fillers(settings: Settings) -> FillerPicker:
    return FillerPicker(
        acks={"en": parse_phrases(settings.AGENT_ACKS_EN), "pt": parse_phrases(settings.AGENT_ACKS_PT)},
        think={"en": settings.AGENT_MSG_FILLER, "pt": settings.AGENT_MSG_FILLER_PT},
        progress={"en": settings.AGENT_MSG_PROGRESS, "pt": settings.AGENT_MSG_PROGRESS_PT},
    )


def apology_for(settings: Settings, lang: str | None) -> str:
    if (lang or "").strip().lower().startswith("pt") and settings.AGENT_MSG_APOLOGY_PT:
        return settings.AGENT_MSG_APOLOGY_PT
    return settings.AGENT_MSG_APOLOGY


class VoiceAgent(Agent):
    def __init__(self, *, brain: Brain, settings: Settings, call_id: str, ticker: Ticker | None = None) -> None:
        super().__init__(instructions="")
        self._ticker: Ticker = ticker or NullTicker()
        # Set when the brain's first words are on their way to TTS: the ticks keep
        # going until that audio starts (tts_node), so the wait has no silent tail.
        self._ticks_until_audio = False
        self._brain = brain
        self._settings = settings
        self._call_id = call_id
        self._turn_id = 0
        self.language: str | None = None
        self._fillers = build_fillers(settings)
        self._log_cascade_turn = True  # the audio agent turns it off while a fallback turn runs
        # Which brain session this call talks to. The entrypoint gives a verified caller a lasting one.
        self.sessions = CallSession(call_id, None, lambda: "")

    async def on_user_turn_completed(self, turn_ctx: Any, new_message: Any) -> None:
        s = self._settings
        said = new_message.text_content or ""
        if is_reset_phrase(said, s.AGENT_SESSION_RESET_PHRASES, name=s.AGENT_ASSISTANT_NAME):
            self.sessions.reset()
            await self.update_chat_ctx(llm.ChatContext.empty())
            portuguese = (self.language or "").lower().startswith("pt")
            await self.say_line(s.AGENT_MSG_SESSION_RESET_PT if portuguese else s.AGENT_MSG_SESSION_RESET)
            raise StopResponse()  # the command is not a question for the brain
        self.sessions.turn()
        if self.sessions.take_notice():
            portuguese = (self.language or "").lower().startswith("pt")
            try:
                await self.say_line(s.AGENT_MSG_SESSION_FRESH_PT if portuguese else s.AGENT_MSG_SESSION_FRESH)
            except Exception:  # an error here would cost the caller the reply itself
                logger.exception("session notice not said")

    async def say_line(self, text: str) -> None:
        """Queue a fixed line. Not awaited to its end: it plays ahead of the reply being prepared."""
        say_fixed(self.session, self._settings, text, clips=getattr(self, "_clips", None))

    async def llm_node(self, chat_ctx: Any, tools: Any, model_settings: Any) -> AsyncIterator[str | FlushSentinel]:
        self._turn_id += 1
        s = self._settings
        history = history_from_chat_items(chat_ctx.items, strip_prefixes=self._fillers.phrases())
        started = time.monotonic()
        outcome = {"value": "ok"}
        spoke = {"first": False}

        def failed(kind: str) -> None:
            # After the first words, a failure cuts the reply short: "partial".
            outcome["value"] = "partial" if spoke["first"] else kind
            metrics.BRAIN_FAILURES.labels(kind=kind).inc()

        reply = self._brain.reply(
            history, call_id=self.sessions.request(), turn_id=self._turn_id, language=self.language
        )
        lang = self.language
        stages = [
            (s.AGENT_ACK_AFTER_S, lambda: self._fillers.ack(lang)),
            (s.AGENT_FILLER_AFTER_S, lambda: self._fillers.think(lang)),
        ]
        self._ticks_until_audio = False
        self._ticker.stop()  # a new turn starts quiet
        completed = False
        first_text_s: float | None = None
        turn_tools: dict[str, bool | None] = {"preamble": None}  # None: no tool this turn
        # Ticks started by a progress line: the brain's next words hand them to
        # tts_node, which stops them when those words start sounding.
        tool_wait = {"ticking": False}
        brain = guarded(reply, timeout_s=s.AGENT_BRAIN_TIMEOUT_S, apology=apology_for(s, lang), on_failure=failed)
        brain = with_progress(brain, after_s=s.AGENT_PROGRESS_AFTER_S, line=lambda: self._fillers.progress(lang))
        try:
            async for chunk in with_fillers(brain, stages=stages):
                if isinstance(chunk, ToolProgress):
                    if chunk.running:
                        if turn_tools["preamble"] is None:
                            turn_tools["preamble"] = spoke["first"]
                        if spoke["first"]:
                            # Speak what the brain said before the tool NOW: LiveKit's
                            # sentence tokenizer would otherwise hold the last sentence
                            # until more text arrives, i.e. until the tool is done.
                            yield FlushSentinel()
                    continue
                if isinstance(chunk, Filler):
                    metrics.FILLERS.labels(kind=chunk.kind).inc()
                    self._ticker.stop()  # never tick over our own words
                    yield chunk + " "  # ours, not the brain's
                    # End the TTS segment now. Without this LiveKit's sentence tokenizer
                    # holds a line under 20 characters until more text arrives, and the
                    # ack would only be heard glued to the brain's first sentence.
                    yield FlushSentinel()
                    if not spoke["first"]:
                        # "loading" ticks fill the wait after the ack/thinking line.
                        if s.AGENT_TICKS:
                            self._ticker.start()
                    elif s.AGENT_TOOL_TICKS:
                        # A progress line: a tool is still running after the brain
                        # spoke (an agent call can take a minute). Tick through the
                        # rest of the wait, starting once the line has been heard.
                        self._ticker.start(delay_s=s.AGENT_TOOL_TICKS_DELAY_S)
                        tool_wait["ticking"] = True
                    continue
                if spoke["first"] and turn_tools["preamble"] is not None and chunk.startswith("\n"):
                    # A new paragraph after a tool round: its own sentence, not glued
                    # to the preamble. Only in a tool turn, so a plain answer's
                    # paragraphs keep their prosody.
                    yield FlushSentinel()
                if not spoke["first"]:
                    spoke["first"] = True
                    # Keep ticking until the answer's audio starts (tts_node); the
                    # deadline covers a TTS that never produces any.
                    self._ticks_until_audio = True
                    self._ticker.stop_later(s.AGENT_TICKS_MAX_TAIL_S)
                    if outcome["value"] == "ok":  # an apology is not brain latency
                        first_text_s = time.monotonic() - started
                        metrics.STAGE_SECONDS.labels(stage="brain_first_text").observe(first_text_s)
                elif tool_wait["ticking"] and chunk.strip():
                    # The tool is done and the brain speaks again: tick until these
                    # words sound, as after the first words.
                    tool_wait["ticking"] = False
                    self._ticks_until_audio = True
                    self._ticker.stop_later(s.AGENT_TICKS_MAX_TAIL_S)
                yield chunk
            completed = True
        finally:
            # Barge-in, error, or tool-wait ticks no words will follow: never leave
            # the ticks running.
            if tool_wait["ticking"] or not (completed and self._ticks_until_audio):
                self._ticks_until_audio = False
                self._ticker.stop()
        metrics.TURNS.labels(outcome=outcome["value"]).inc()
        if self._log_cascade_turn:  # only a turn that ran to its end reaches here (a barge-in cancels it)
            log_cascade_turn(
                call_id=self._call_id,
                turn_id=self._turn_id,
                rounds=0 if turn_tools["preamble"] is None else 1,
                first_text_s=first_text_s,
                end="complete" if outcome["value"] == "ok" else "error",
            )
        if turn_tools["preamble"] is not None:
            metrics.TOOL_TURNS.labels(preamble="yes" if turn_tools["preamble"] else "no").inc()

    async def tts_node(self, text: AsyncIterable[str], model_settings: Any) -> AsyncIterator[rtc.AudioFrame]:
        """LiveKit's TTS, plus: stop the ticks when the brain's answer starts sounding."""
        try:
            async for frame in Agent.default.tts_node(self, text, model_settings):
                if self._ticks_until_audio:
                    self._ticks_until_audio = False
                    self._ticker.stop()
                yield frame
        finally:
            if self._ticks_until_audio:  # interrupted before the answer was heard
                self._ticks_until_audio = False
                self._ticker.stop()


def ticks_needed(settings: Settings) -> bool:
    """Whether a call needs the background tick player at all."""
    return settings.AGENT_TICKS or settings.AGENT_TOOL_TICKS


async def entrypoint(ctx: JobContext) -> None:
    settings = get_settings()
    await ctx.connect()
    outbound = outbound_from_metadata(ctx.room.metadata or "")
    call_id = ctx.room.name
    # One brain per call, closed with the call: its HTTP/NATS client is bound
    # to this call's event loop.
    audio_mode = settings.AGENT_BRAIN.strip().lower() == "audio"
    # With the talking model the regular brain is the inner one (it answers ask_assistant
    # and writes the opening of an outbound call).
    brain_settings = inner_settings(settings) if audio_mode else settings
    brain = build_brain(brain_settings)
    ctx.add_shutdown_callback(brain.aclose)
    ticker: Ticker | None = None
    if ticks_needed(settings):
        player = BackgroundAudioPlayer()
        await player.start(room=ctx.room)
        ctx.add_shutdown_callback(player.aclose)
        ticker = BackgroundTicker(
            player,
            delay_s=settings.AGENT_TICKS_DELAY_S,
            volume=settings.AGENT_TICKS_VOLUME,
            interval_s=settings.AGENT_TICKS_INTERVAL_S,
        )
    agent: VoiceAgent
    if audio_mode:
        ensure_clips(settings, shared_clips())  # a line still missing: render again, in the background
        from voice_agent.audio_agent import build_audio_agent  # imports this module

        agent, close_audio = build_audio_agent(settings, brain=brain, call_id=call_id, ticker=ticker)
        ctx.add_shutdown_callback(close_audio)
    else:
        agent = VoiceAgent(brain=brain, settings=settings, call_id=call_id, ticker=ticker)
    agent.sessions = call_session(settings, brain_settings, call_id, ctx.room, outbound=outbound is not None)
    vad = await asyncio.to_thread(shared_vad)  # first load reads the model from disk
    session = build_session(settings, vad=vad)
    if session.stt is not None:  # built per call: its HTTP clients (hosted, fallback chain) close with the call
        ctx.add_shutdown_callback(session.stt.aclose)
    state = {"agent": "initializing", "voice": settings.AGENT_VOICE_EN}

    voice_en, voice_pt = voice_switching(settings)

    barge_log = BargeInLog(call_id)

    @session.on("user_input_transcribed")
    def _on_transcript(ev: Any) -> None:
        note = getattr(agent, "note_user_transcript", None)
        if note is not None:
            note(ev.transcript)  # a word count for the turn log; the text itself is never logged
        if not ev.is_final:
            return
        if ev.language:
            agent.language = ev.language
        voice = voice_for_language(ev.language, en=voice_en, pt=voice_pt, current=state["voice"])
        if voice != state["voice"]:
            state["voice"] = voice
            if session.tts is not None:
                session.tts.update_options(voice=voice)  # type: ignore[attr-defined]

    @session.on("agent_state_changed")
    def _on_agent_state(ev: Any) -> None:
        state["agent"] = ev.new_state
        barge_log.agent_state(ev.new_state)

    @session.on("user_state_changed")
    def _on_user_state(ev: Any) -> None:
        if ev.new_state == "speaking" and state["agent"] == "speaking":
            metrics.BARGE_INS.inc()
        barge_log.user_state(ev.new_state)

    @session.on("agent_false_interruption")
    def _on_false_interruption(ev: Any) -> None:
        barge_log.false_interruption(bool(ev.resumed))

    @session.on("metrics_collected")
    def _on_metrics(ev: Any) -> None:
        metrics.record_livekit_metrics(ev.metrics)

    @session.on("error")
    def _on_error(ev: Any) -> None:
        metrics.record_error(ev)

    metrics.CALLS.inc()
    logger.info(f"voice call started: {call_id}")
    if noise_filter_mode(settings.AGENT_NOISE_FILTER) == "deepfilter":

        def make_filter() -> DeepFilter:
            return make_deepfilter(settings)

        # Built off the loop: loading takes a few hundred ms, which stalled the agent on the first frame.
        filter_task = start_filter_build(make_filter, ctx.add_shutdown_callback)  # overlaps session.start
        # The filter runs at 48 kHz only, so the room input is asked for 48 kHz mono.
        await session.start(
            room=ctx.room,
            agent=agent,
            room_options=room_io.RoomOptions(audio_input=room_io.AudioInputOptions(sample_rate=DENOISE_RATE)),
        )
        prebuilt = await filter_task
        source = session.input.audio
        if source is None:  # never cost a call: go on without the filter
            logger.warning("noise filter off: the session has no audio input")
            metrics.NOISE_FILTER_FAILURES.labels(reason="no_input").inc()
        else:
            denoised = DenoisedAudioInput(
                source,
                make_filter,
                prebuilt=prebuilt,
                input_gain_db=settings.AGENT_NOISE_FILTER_INPUT_GAIN_DB,
            )
            session.input.audio = denoised

            async def _close_filter() -> None:
                denoised.close()

            ctx.add_shutdown_callback(_close_filter)
    else:
        await session.start(room=ctx.room, agent=agent)
    if outbound is not None:
        await run_outbound(ctx, session, settings, outbound, brain=brain)
    elif settings.AGENT_GREETING:
        # Audio mode: the greeting in the talking model's voice (one voice), from the clip cache.
        await say_greeting(session, settings, clips=shared_clips() if audio_mode else None)
    start_missed_answers(agent, ctx.room, outbound)


def start_missed_answers(agent: Any, room: Any, outbound: dict[str, str] | None) -> bool:
    """Audio mode, a call IN: tell what this caller missed on their last call, after the greeting.

    Never on an outbound call: whoever answers that number (or its voicemail) is not known to be the caller.
    """
    start_missed = getattr(agent, "start_missed", None)
    if start_missed is None or outbound is not None:
        return False
    from voice_agent.audio_late import caller_key

    start_missed(asserted_caller(room) or caller_key(room))
    return True


def make_deepfilter(settings: Settings) -> DeepFilter:
    return DeepFilter(settings.AGENT_NOISE_FILTER_LIB, attenuation_limit_db=settings.AGENT_NOISE_FILTER_ATTENUATION_DB)


def worker_options(settings: Settings) -> WorkerOptions:
    stt_mode(settings)  # a typo fails at startup, not on every call
    noise_filter_mode(settings.AGENT_NOISE_FILTER)
    if settings.AGENT_BRAIN.strip().lower() == "audio":
        check_audio_settings(settings)  # no key or a bad inner brain fails here, not on every call
    check_hosted_speech(settings)
    # Threads, not processes: calls share one VAD model and one metrics registry.
    return WorkerOptions(
        entrypoint_fnc=entrypoint,
        job_executor_type=JobExecutorType.THREAD,
        ws_url=settings.LIVEKIT_URL,
        api_key=settings.LIVEKIT_API_KEY,
        api_secret=settings.LIVEKIT_API_SECRET,
        # Simultaneous arrivals: with no call running, LiveKit estimates each job's load as
        # load_threshold (0.7 in prod) / num_idle_processes and reserves that per job it
        # answers "available" to. With 1, the first reservation already reaches 0.7, so a
        # second call arriving in the same instant is refused ("no workers with sufficient
        # capacity") and never retried: that caller waited in an empty room (measured
        # 2026-11-15). N here admits N arrivals at once; it also keeps N runners warm.
        num_idle_processes=max(1, settings.AGENT_IDLE_RUNNERS),
    )
