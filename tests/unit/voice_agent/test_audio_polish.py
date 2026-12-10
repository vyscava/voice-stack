"""One voice (cached clips), the token caps, and the noise filter built off the event loop."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from livekit import rtc
from livekit.agents import FlushSentinel

from core.settings import Settings
from tests.unit.voice_agent.audio_fakes import FakeAudio, audio_turn
from tests.unit.voice_agent.test_audio_agent import Inner, make, run, text_stream
from tests.unit.voice_agent.test_brains import FakeStreamingCall, _client
from tests.unit.voice_agent.test_denoise import HOP, SAMPLE_RATE, Halve, Source, as_float, drain, frame
from voice_agent import audio_agent, audio_clips, metrics, worker
from voice_agent.audio_brain import AudioError, Pcm
from voice_agent.audio_clips import ClipCache, clip_lines, frames_of, render_clip, render_missing, say_greeting
from voice_agent.brains import OpenAICompatBrain, Turn, build_brain
from voice_agent.denoise import DenoisedAudioInput, build_filter_off_loop

MODEL, VOICE = "openai/gpt-audio-mini", "alloy"
PCM = b"\x03\x00" * 480 * 5  # 100 ms


def settings(**kw) -> Settings:
    base = {
        "AGENT_GREETING": "Hi, I'm listening.",
        "AGENT_MSG_FILLER": "Hmm, let me think.",
        "AGENT_MSG_FILLER_PT": "Hum, deixa eu pensar.",
        "AGENT_MSG_PROGRESS": "Still checking.|Almost there.",
        "AGENT_MSG_PROGRESS_PT": "Ainda estou verificando.",
        "AGENT_MSG_APOLOGY": "Sorry!",
        "AGENT_MSG_APOLOGY_PT": "Desculpa!",
        "AGENT_MSG_SESSION_RESET": "New one.",
        "AGENT_MSG_SESSION_RESET_PT": "Nova.",
        "AGENT_MSG_SESSION_FRESH": "Fresh.",
        "AGENT_MSG_SESSION_FRESH_PT": "Do zero.",
    }
    base.update(kw)
    return Settings(**base)


# ---- which lines, and the cache ---------------------------------------------------------


def test_clip_lines_cover_greeting_fillers_progress_and_apology_in_both_languages():
    assert clip_lines(settings()) == [
        "Hi, I'm listening.",
        "Hmm, let me think.",
        "Hum, deixa eu pensar.",
        "Still checking.",
        "Almost there.",
        "Ainda estou verificando.",
        "Sorry!",
        "Desculpa!",
        "New one.",
        "Nova.",
        "Fresh.",
        "Do zero.",
    ]
    assert "Hi" not in " ".join(clip_lines(settings(AGENT_GREETING="")))
    assert clip_lines(settings(AGENT_MSG_APOLOGY_PT="Sorry!")).count("Sorry!") == 1  # no duplicates


def test_the_cache_is_keyed_by_model_voice_and_text():
    cache = ClipCache()
    cache.put(MODEL, "alloy", "Hello. ", PCM)
    assert cache.get(MODEL, "alloy", "Hello.") == PCM  # lookups ignore the trailing space the queue adds
    assert cache.get(MODEL, "nova", "Hello.") is None  # another voice never plays alloy's clip
    assert cache.get("other/model", "alloy", "Hello.") is None


def speech(text: str, seconds: float | None = None) -> bytes:
    """PCM that lasts as long as ``text`` takes to say (12 characters a second) unless told otherwise."""
    return b"\x03\x00" * int(24000 * (seconds if seconds is not None else len(text) / 12))


class LineAudio:
    """An audio model for clip renders: ``answers`` maps a line to (transcript, seconds) or an error."""

    def __init__(self, answers=None, default=None):
        self.answers, self.default, self.requests = answers or {}, default, []
        self.closed = False

    async def stream(self, messages, tools=None):
        from voice_agent.audio_brain import Transcript

        line = messages[-1]["content"].removeprefix("Repeat exactly: ")
        self.requests.append(line)
        answer = self.answers.get(line, self.default)
        if isinstance(answer, Exception):
            raise answer
        spoken, seconds = answer if answer is not None else (line, None)
        if spoken is not None:
            yield Transcript(spoken)
        yield Pcm(speech(line, seconds))

    async def aclose(self):
        self.closed = True


@pytest.mark.asyncio
async def test_a_clip_is_requested_as_repeat_exactly_with_the_configured_voice_and_returns_its_pcm():
    seen = {}

    def handler(request):
        import httpx

        from tests.unit.voice_agent.audio_fakes import b64, delta, sse

        seen["body"] = json.loads(request.content)
        line = "Hmm, let me think."
        return httpx.Response(
            200, content=sse(delta(audio={"data": b64(speech(line)), "transcript": "Hmm, let me think."}))
        )

    pcm = await render_clip(audio_turn(handler), "Hmm, let me think.")
    assert pcm == speech("Hmm, let me think.")
    assert seen["body"]["messages"][-1] == {"role": "user", "content": "Repeat exactly: Hmm, let me think."}
    assert "tools" not in seen["body"]


@pytest.mark.asyncio
async def test_an_empty_or_failed_render_is_an_audio_error_and_never_cached():
    with pytest.raises(AudioError, match="no audio"):
        await render_clip(FakeAudio([]), "x")
    with pytest.raises(AudioError, match="timed out"):
        await render_clip(FakeAudio([5.0, Pcm(PCM)]), "x", timeout_s=0.05)


@pytest.mark.asyncio
async def test_a_model_that_answers_the_greeting_instead_of_repeating_it_is_not_cached(caplog):
    caplog.set_level(logging.WARNING, logger="voice_agent")
    s = settings(AGENT_MSG_FILLER="Hmm.", AGENT_MSG_FILLER_PT="", AGENT_MSG_PROGRESS="", AGENT_MSG_PROGRESS_PT="")
    s = s.model_copy(update={"AGENT_GREETING": "Hi, how can I help you today?", "AGENT_MSG_APOLOGY_PT": ""})
    answer = ("Hello! I can help with the house, your calendar and tasks. What do you need?", 4.0)
    audio = LineAudio({"Hi, how can I help you today?": answer})
    cache = ClipCache()
    missing, permanent = await render_missing(s, cache, audio)
    assert cache.get(MODEL, VOICE, "Hi, how can I help you today?") is None  # an answer, not the greeting
    assert missing >= 1 and not permanent  # counts as missing: retried
    assert "wanted 'Hi, how can I help you today?'" in caplog.text and "I can help with the house" in caplog.text


@pytest.mark.asyncio
async def test_a_verbatim_transcript_passes_whatever_its_case_and_punctuation():
    line = "Hi, I'm listening."
    pcm = await render_clip(LineAudio({line: ("hi im listening", None)}), line)
    assert pcm == speech(line)


@pytest.mark.asyncio
async def test_without_a_transcript_only_the_duration_is_checked_and_a_long_clip_is_rejected():
    line = "Still checking."
    assert await render_clip(LineAudio({line: (None, None)}), line) == speech(line)
    with pytest.raises(AudioError, match="outside"):
        await render_clip(LineAudio({line: (line, 20.0)}), line)  # a right transcript, far too long
    with pytest.raises(AudioError, match="outside"):
        await render_clip(LineAudio({line: (None, 0.05)}), line)  # too short to be the line


def test_duration_bounds_scale_with_the_line_and_cap_at_15_seconds():
    low, high = audio_clips.duration_bounds("x" * 60)
    assert (low, high) == (pytest.approx(2.4), pytest.approx(10.0))
    assert audio_clips.duration_bounds("x" * 100)[1] == 15.0
    assert audio_clips.duration_bounds("x" * 1000)[1] == 15.0
    assert audio_clips.duration_bounds("Hi")[1] == 2.0


@pytest.mark.asyncio
async def test_render_missing_renders_what_is_absent_three_at_a_time_greeting_first():
    s = settings()
    lines = clip_lines(s)
    cache = ClipCache()
    cache.put(MODEL, VOICE, lines[1], PCM)  # already there: not rendered again
    audio = LineAudio()
    assert await render_missing(s, cache, audio) == (0, False)
    assert audio.requests[0] == lines[0] and lines[1] not in audio.requests
    assert all(cache.get(MODEL, VOICE, line) is not None for line in lines)


@pytest.mark.asyncio
async def test_the_first_failed_line_stops_the_pass():
    s = settings()
    lines = clip_lines(s)
    audio = LineAudio({lines[0]: AudioError("HTTP 500", status=500)})
    cache = ClipCache()
    missing, permanent = await render_missing(s, cache, audio)
    assert not permanent
    assert len(audio.requests) <= audio_clips.RENDER_CONCURRENCY  # the rest were never started
    assert missing == len(lines) - (len(audio.requests) - 1)


@pytest.mark.asyncio
async def test_concurrency_never_exceeds_three():
    live = {"now": 0, "max": 0}

    class Slow(LineAudio):
        async def stream(self, messages, tools=None):
            live["now"] += 1
            live["max"] = max(live["max"], live["now"])
            await asyncio.sleep(0.02)
            try:
                async for event in super().stream(messages, tools):
                    yield event
            finally:
                live["now"] -= 1

    assert await render_missing(settings(), ClipCache(), Slow()) == (0, False)
    assert live["max"] == 3


def test_a_client_error_is_permanent_but_rate_limits_timeouts_and_server_errors_are_not():
    assert AudioError("x", status=401).permanent and AudioError("x", status=400).permanent
    assert not any(AudioError("x", status=c).permanent for c in (408, 429, 500, 503))
    assert not AudioError("no status").permanent


@pytest.mark.asyncio
async def test_a_4xx_makes_the_render_give_up_without_retrying(monkeypatch, caplog):
    caplog.set_level(logging.ERROR, logger="voice_agent")
    audio = LineAudio(default=AudioError("HTTP 400: bad voice", status=400))
    monkeypatch.setattr(audio_clips, "build_audio_turn", lambda s: audio)
    monkeypatch.setattr(audio_clips, "RETRY_S", 0.01)
    monkeypatch.setattr(audio_clips, "_gave_up", {})
    s = settings()
    await asyncio.to_thread(audio_clips._render_thread, s)
    assert len(audio.requests) <= audio_clips.RENDER_CONCURRENCY  # one pass, no second
    # A dict of key -> when it was refused (#39): the refusal expires, so what
    # matters is that a FRESH timestamp was recorded, not merely membership.
    refused_at = audio_clips._gave_up[(s.AGENT_AUDIO_MODEL, s.AGENT_AUDIO_VOICE)]
    assert isinstance(refused_at, float)
    assert "giving up with" in caplog.text and "not rendered" in caplog.text and audio.closed


@pytest.mark.asyncio
async def test_a_transient_failure_is_retried_with_backoff_then_given_up_with_the_missing_count(monkeypatch, caplog):
    caplog.set_level(logging.ERROR, logger="voice_agent")
    audio = LineAudio(default=AudioError("HTTP 503", status=503))
    monkeypatch.setattr(audio_clips, "build_audio_turn", lambda s: audio)
    monkeypatch.setattr(audio_clips, "RETRY_S", 0.01)
    monkeypatch.setattr(audio_clips, "MAX_PASSES", 3)
    monkeypatch.setattr(audio_clips, "_gave_up", {})
    s = settings()
    await asyncio.to_thread(audio_clips._render_thread, s)
    assert len(audio.requests) >= 3  # a pass each time
    assert f"giving up with {len(clip_lines(s))} lines not rendered" in caplog.text
    assert not audio_clips._gave_up  # transient: a later call may try again


def test_a_call_finding_a_line_missing_retriggers_the_render_but_not_in_a_storm(monkeypatch):
    started = []
    monkeypatch.setattr(audio_clips, "_render_thread", lambda s: started.append(s))
    monkeypatch.setattr(audio_clips, "_thread", None)
    monkeypatch.setattr(audio_clips, "_last_start", 0.0)
    monkeypatch.setattr(audio_clips, "_gave_up", {})
    s = settings()
    full = ClipCache()
    for line in clip_lines(s):
        full.put(MODEL, VOICE, line, PCM)
    audio_clips.ensure_clips(s, full)
    assert started == []  # nothing missing
    audio_clips.ensure_clips(s, ClipCache())
    audio_clips._thread.join()
    assert len(started) == 1
    audio_clips.ensure_clips(s, ClipCache())
    assert len(started) == 1  # inside the re-trigger interval
    monkeypatch.setattr(audio_clips, "_last_start", 0.0)
    audio_clips._gave_up[(MODEL, VOICE)] = time.monotonic()
    audio_clips.ensure_clips(s, ClipCache())
    assert len(started) == 1  # refused with a client error: never again


@pytest.mark.asyncio
async def test_frames_of_makes_20ms_24khz_frames():
    frames = [f async for f in frames_of(PCM)]
    assert [f.samples_per_channel for f in frames] == [480] * 5 and frames[0].sample_rate == 24000


# ---- the greeting -----------------------------------------------------------------------


class Session:
    def __init__(self):
        self.calls: list[tuple] = []

    async def say(self, text, **kw):
        self.calls.append((text, kw))


@pytest.mark.asyncio
async def test_the_greeting_plays_the_cached_clip_through_say_audio():
    s = settings()
    cache = ClipCache()
    cache.put(MODEL, VOICE, s.AGENT_GREETING, PCM)
    session = Session()
    before = metrics.AUDIO_CLIPS.labels(source="cached")._value.get()
    await say_greeting(session, s, clips=cache)
    ((text, kw),) = session.calls
    assert text == "Hi, I'm listening."
    assert sum([f.samples_per_channel async for f in kw["audio"]]) == 2400  # the clip's frames, not TTS
    assert metrics.AUDIO_CLIPS.labels(source="cached")._value.get() == before + 1


@pytest.mark.asyncio
async def test_the_greeting_uses_tts_when_no_clip_is_ready_or_outside_audio_mode():
    s = settings()
    session = Session()
    await say_greeting(session, s, clips=ClipCache())
    await say_greeting(session, s, clips=None)
    assert session.calls == [("Hi, I'm listening.", {}), ("Hi, I'm listening.", {})]


def test_say_accepts_an_audio_argument_in_this_livekit():
    import inspect

    from livekit.agents import AgentSession

    assert "audio" in inspect.signature(AgentSession.say).parameters


# ---- fillers and the apology in tts_node ------------------------------------------------


def tts_spy(monkeypatch):
    spoken: list[list] = []

    async def fake_tts(self, text, model_settings):
        spoken.append([t async for t in text])
        yield rtc.AudioFrame(b"\x09\x00" * 480, 24000, 1, 480)

    monkeypatch.setattr(worker.VoiceAgent, "tts_node", fake_tts)
    return spoken


def agent_with(clips):
    agent = make(FakeAudio(), AGENT_GREETING="Hi.")
    agent._clips = clips
    return agent


async def play(agent, *items):
    channel = audio_agent.TurnChannel()
    agent._channels.append(channel)
    for kind, value in items:
        channel.put(kind, value)
    channel.put("end")
    return [f async for f in agent.tts_node(text_stream("transcript"), None)]


@pytest.mark.asyncio
async def test_a_filler_plays_its_cached_clip_and_not_the_tts(monkeypatch):
    spoken = tts_spy(monkeypatch)
    agent = agent_with(ClipCache())
    s = agent._settings
    agent._clips.put(s.AGENT_AUDIO_MODEL, s.AGENT_AUDIO_VOICE, "Hmm, let me think.", PCM)
    before = metrics.AUDIO_CLIPS.labels(source="cached")._value.get()
    frames = await play(agent, ("tts", "Hmm, let me think. "), ("tts", FlushSentinel()), ("pcm", b"\x05\x00" * 480))
    assert spoken == []  # the TTS was never asked
    assert b"".join(bytes(f.data) for f in frames) == PCM + b"\x05\x00" * 480
    assert metrics.AUDIO_CLIPS.labels(source="cached")._value.get() == before + 1


@pytest.mark.asyncio
async def test_the_apology_plays_its_cached_clip(monkeypatch):
    spoken = tts_spy(monkeypatch)
    agent = agent_with(ClipCache())
    s = agent._settings
    agent._clips.put(s.AGENT_AUDIO_MODEL, s.AGENT_AUDIO_VOICE, s.AGENT_MSG_APOLOGY, PCM)
    frames = await play(agent, ("tts", s.AGENT_MSG_APOLOGY))
    assert spoken == [] and b"".join(bytes(f.data) for f in frames) == PCM


@pytest.mark.asyncio
async def test_a_line_with_no_clip_falls_back_to_the_tts_and_dynamic_text_always_does(monkeypatch):
    spoken = tts_spy(monkeypatch)
    agent = agent_with(ClipCache())  # nothing rendered yet
    before = metrics.AUDIO_CLIPS.labels(source="tts")._value.get()
    frames = await play(agent, ("tts", "Hmm, let me think. "), ("tts", FlushSentinel()), ("tts", "Dynamic answer."))
    assert spoken == [["Hmm, let me think. "], ["Dynamic answer."]]
    assert len(frames) == 2
    assert metrics.AUDIO_CLIPS.labels(source="tts")._value.get() == before + 1  # only the fixed line counts


@pytest.mark.asyncio
async def test_a_clip_for_another_voice_is_not_played(monkeypatch):
    spoken = tts_spy(monkeypatch)
    agent = agent_with(ClipCache())
    agent._clips.put(agent._settings.AGENT_AUDIO_MODEL, "nova", "Hmm, let me think.", PCM)  # the call speaks alloy
    await play(agent, ("tts", "Hmm, let me think. "))
    assert spoken == [["Hmm, let me think. "]]


@pytest.mark.asyncio
async def test_the_think_filler_of_a_tool_turn_reaches_tts_node_as_the_cached_clip(monkeypatch):
    """End to end through llm_node: the queue the agent builds, then played by tts_node."""
    from voice_agent.audio_brain import ToolCall

    spoken = tts_spy(monkeypatch)
    ask = ToolCall("c1", "ask_assistant", json.dumps({"question": "q"}))
    agent = make(FakeAudio([ask], [Pcm(b"\x07\x00" * 480)]), Inner(delay=0.2), AGENT_ACK_AFTER_S=0.03)
    s = agent._settings
    agent._clips.put(s.AGENT_AUDIO_MODEL, s.AGENT_AUDIO_VOICE, s.AGENT_MSG_FILLER, PCM)
    await run(agent)
    channel = agent._channels[-1]
    played = [f async for f in agent.tts_node(text_stream("t"), None)]
    assert spoken == [] and channel.claimed
    assert b"".join(bytes(f.data) for f in played) == PCM + b"\x07\x00" * 480


# ---- token caps -------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_agent_llm_max_tokens_reaches_the_request():
    client, completions = _client(["ok"])
    brain = build_brain(Settings(AGENT_BRAIN="openai", AGENT_LLM_MAX_TOKENS=777))
    assert brain._max_tokens == 777
    assert build_brain(Settings(AGENT_BRAIN="openai"))._max_tokens == 300  # default: nothing changes
    brain._client = client
    _ = [c async for c in brain.reply([Turn("user", "hi")], call_id="c", turn_id=1, language=None)]
    assert completions.kwargs["max_tokens"] == 777


@pytest.mark.asyncio
async def test_the_ask_brain_has_its_own_cap_on_the_same_client():
    client, completions = _client(["ok"])
    brain = OpenAICompatBrain(client=client, model="m", system_prompt="s", max_tokens=300)
    ask = brain.with_max_tokens(800)
    assert ask._client is client and ask is not brain
    _ = [c async for c in ask.reply([Turn("user", "hi")], call_id="c", turn_id=1, language=None)]
    assert completions.kwargs["max_tokens"] == 800
    _ = [c async for c in brain.reply([Turn("user", "hi")], call_id="c", turn_id=1, language=None)]
    assert completions.kwargs["max_tokens"] == 300


def test_build_audio_agent_gives_ask_assistant_the_ask_cap_and_leaves_the_brain_alone():
    s = settings(AGENT_BRAIN="audio", AGENT_AUDIO_ASK_MAX_TOKENS=1234, AGENT_LLM_MAX_TOKENS=300)
    brain = OpenAICompatBrain(client=SimpleNamespace(), model="m", system_prompt="s", max_tokens=300)
    agent, _ = audio_agent.build_audio_agent(s, brain=brain, call_id="c")
    assert agent._ask_brain._max_tokens == 1234 and agent._brain._max_tokens == 300


def test_the_audio_defaults_keep_300_and_800():
    s = Settings()
    assert (s.AGENT_LLM_MAX_TOKENS, s.AGENT_AUDIO_ASK_MAX_TOKENS) == (300, 800)
    for voice in ("shimmer", "coral", "marin", "sage", "nova"):
        assert voice in Settings.model_fields["AGENT_AUDIO_VOICE"].description
    assert s.AGENT_AUDIO_VOICE == "alloy"


@pytest.mark.asyncio
async def test_a_reply_cut_by_the_token_cap_is_logged_at_warning(caplog):
    caplog.set_level(logging.WARNING, logger="voice_agent")
    lines = [
        "data: " + json.dumps({"choices": [{"delta": {"content": "one, two,"}}]}),
        "",
        "data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": "length"}]}),
        "",
        "data: [DONE]",
        "",
    ]
    client, completions = _client([])
    completions.create = lambda **kw: FakeStreamingCall(lines, [])
    brain = OpenAICompatBrain(client=client, model="m", system_prompt="s", max_tokens=42)
    out = [c async for c in brain.reply([Turn("user", "list")], call_id="c", turn_id=1, language=None)]
    assert out == ["one, two,"]
    assert "cut off by max_tokens=42" in caplog.text


@pytest.mark.asyncio
async def test_a_normal_finish_is_not_logged(caplog):
    caplog.set_level(logging.WARNING, logger="voice_agent")
    lines = [
        "data: " + json.dumps({"choices": [{"delta": {"content": "a long answer"}, "finish_reason": "stop"}]}),
        "",
        "data: [DONE]",
        "",
    ]
    client, completions = _client([])
    completions.create = lambda **kw: FakeStreamingCall(lines, [])
    brain = OpenAICompatBrain(client=client, model="m", system_prompt="s")
    _ = [c async for c in brain.reply([Turn("user", "x")], call_id="c", turn_id=1, language=None)]
    assert "cut off" not in caplog.text


# ---- noise filter off the loop ----------------------------------------------------------


@pytest.mark.asyncio
async def test_the_filter_is_built_on_a_worker_thread():
    threads = []

    def make_filter():
        threads.append(threading.current_thread())
        return Halve()

    built = await build_filter_off_loop(make_filter)
    assert isinstance(built, Halve) and threads[0] is not threading.main_thread()
    assert threads[0] is not threading.current_thread()


@pytest.mark.asyncio
async def test_a_filter_that_cannot_be_built_gives_none_so_the_lazy_path_reports_it():
    def broken():
        raise OSError("cannot open shared object")

    assert await build_filter_off_loop(broken) is None


def test_a_prebuilt_filter_is_used_without_calling_make_filter_on_the_first_frame():
    halve = Halve()
    calls = []
    samples = np.full(2400, 0.4, dtype=np.float32)
    inp = DenoisedAudioInput(
        Source([frame(samples), frame(samples)]), lambda: calls.append(1) or Halve(), prebuilt=halve
    )
    first, second = drain(inp, 2)
    assert calls == [] and halve.hops == 10 and first.sample_rate == SAMPLE_RATE
    inp.close()
    assert halve.closed


def test_without_a_prebuilt_filter_the_lazy_path_still_builds_on_the_first_frame():
    halve = Halve()
    samples = np.full(HOP * 2, 0.4, dtype=np.float32)
    inp = DenoisedAudioInput(Source([frame(samples)]), lambda: halve, prebuilt=None)
    drain(inp, 1)
    assert halve.hops == 2


@pytest.mark.asyncio
async def test_a_built_filter_is_closed_even_if_the_session_never_starts():
    """session.start failed or was cancelled: nobody installs the filter, the shutdown callback closes it."""
    from voice_agent.denoise import start_filter_build

    callbacks = []
    halve = Halve()
    task = start_filter_build(lambda: halve, callbacks.append)
    assert len(callbacks) == 1  # registered before the build can finish or anything can fail
    # the call ends without anyone awaiting the task
    await callbacks[0]()
    assert task.done() and halve.closed
    await callbacks[0]()  # shutdown callbacks may run twice: close is idempotent


@pytest.mark.asyncio
async def test_a_filter_that_could_not_be_built_leaves_nothing_to_close():
    from voice_agent.denoise import start_filter_build

    def broken():
        raise OSError("no library")

    callbacks = []
    start_filter_build(broken, callbacks.append)
    await callbacks[0]()  # does not raise


@pytest.mark.asyncio
async def test_the_filter_build_overlaps_the_session_start():
    from voice_agent.denoise import start_filter_build

    events = []

    def slow_build():
        import time

        time.sleep(0.05)
        events.append("built")
        return Halve()

    task = start_filter_build(slow_build, lambda cb: None)
    events.append("session.start running")  # the loop is free while the filter builds
    await asyncio.sleep(0)
    assert events == ["session.start running"]
    assert isinstance(await task, Halve) and events[-1] == "built"


@pytest.mark.asyncio
async def test_a_rejected_clip_does_not_stop_the_pass_but_a_service_error_does():
    s = settings()
    lines = clip_lines(s)
    answer = ("Sure, here is a long answer that is not the line.", 4.0)
    audio = LineAudio({lines[2]: answer})  # a middle line the model always answers instead of repeating
    cache = ClipCache()
    missing, permanent = await render_missing(s, cache, audio)
    assert (missing, permanent) == (1, False)
    assert cache.get(MODEL, VOICE, lines[2]) is None
    assert all(cache.get(MODEL, VOICE, line) is not None for i, line in enumerate(lines) if i != 2)
    assert len(audio.requests) == len(lines)  # every line was tried, those after the reject too
    for status in (429, 503):  # service errors stop it (covered for 500 above)
        failing = LineAudio({lines[2]: AudioError("x", status=status)})
        await render_missing(s, ClipCache(), failing)
        assert len(failing.requests) < len(lines)


def test_a_filter_closed_by_shutdown_passes_frames_through_without_logging_an_error(caplog):
    caplog.set_level(logging.ERROR, logger="voice_agent")
    halve = Halve()
    samples = np.full(2400, 0.4, dtype=np.float32)
    before = metrics.NOISE_FILTER_FAILURES.labels(reason="error")._value.get()
    inp = DenoisedAudioInput(Source([frame(samples) for _ in range(3)]), lambda: halve, prebuilt=halve)
    first, second, third = [drain(inp, 1)[0], None, None]
    halve.close()  # start_filter_build's shutdown callback runs before the input's own close
    second, third = drain(inp, 1)[0], drain(inp, 1)[0]
    assert np.allclose(as_float(second), as_float(frame(samples)), atol=1e-3)  # raw, not filtered
    assert np.allclose(as_float(third), as_float(frame(samples)), atol=1e-3)
    assert caplog.text == "" and metrics.NOISE_FILTER_FAILURES.labels(reason="error")._value.get() == before
    assert first.samples_per_channel == 2400
