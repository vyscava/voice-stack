"""AGENT_BRAIN=audio: the llm_node/tts_node handoff, the tool round trip and the fallback to the cascade."""

from __future__ import annotations

import asyncio
import json
import logging

import httpx
import pytest
from livekit import rtc
from livekit.agents import FlushSentinel

from core.settings import Settings
from tests.unit.voice_agent.audio_fakes import KEY, FakeAudio, Pieces, audio_turn, b64, chat_ctx, delta, failing, sse
from voice_agent import audio_agent, metrics, worker
from voice_agent.audio_agent import AudioVoiceAgent, FrameBuilder
from voice_agent.audio_brain import AudioError, Pcm, ToolCall, Transcript
from voice_agent.audio_persona import RULES, PersonaCache
from voice_agent.brains import Turn

ASK = ToolCall("call_1", "ask_assistant", json.dumps({"question": "Did the backup finish?"}))


def _settings(**kw) -> Settings:
    base = {
        "AGENT_ASR_URL": "http://asr:5001",
        "AGENT_TTS_URL": "http://tts:5002/",
        "AGENT_BRAIN": "audio",
        "AGENT_AUDIO_TIMEOUT_S": 1.0,
        "AGENT_ACK_AFTER_S": 0.03,
        "AGENT_FILLER_AFTER_S": 0.0,
        "AGENT_PROGRESS_AFTER_S": 0.0,
        "AGENT_MSG_FILLER": "Hmm, let me think.",
        "AGENT_MSG_APOLOGY": "Sorry!",
    }
    base.update(kw)
    return Settings(**base)


class Inner:
    """The regular brain: records requests, answers after ``delay``."""

    def __init__(self, text="The backup finished.", delay=0.0, fail=False):
        self.text, self.delay, self.fail, self.seen = text, delay, fail, []

    async def reply(self, history, *, call_id, turn_id, language):
        self.seen.append((history, call_id, turn_id, language))
        await asyncio.sleep(self.delay)
        if self.fail:
            raise RuntimeError("down")
        yield self.text

    async def aclose(self):
        pass


def make(audio, inner=None, **kw):
    persona = PersonaCache(default="You are Test.", ttl_s=60)
    return AudioVoiceAgent(audio=audio, persona=persona, brain=inner or Inner(), settings=_settings(**kw), call_id="c")


async def run(agent, *pairs):
    return [c async for c in agent.llm_node(chat_ctx(*(pairs or (("user", "hi"),))), None, None)]


def queued(agent):
    """What the last turn put on its channel (it stays unclaimed until a tts_node takes it)."""
    channel = agent._channels[-1]
    items = []
    while not channel.queue.empty():
        items.append(channel.queue.get_nowait())
    return items


def shape(items):
    return [(k, "<flush>" if isinstance(v, FlushSentinel) else v) for k, v in items]


def audio_count(outcome):
    return metrics.AUDIO_TURNS.labels(outcome=outcome)._value.get()


# ---- the happy path ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_transcript_is_the_text_and_the_audio_goes_on_the_queue():
    audio = FakeAudio([Transcript("Hello "), Pcm(b"\x01\x00" * 4), Transcript("there."), Pcm(b"\x02\x00" * 4)])
    agent = make(audio)
    before = audio_count("audio")
    assert await run(agent) == ["Hello ", "there."]
    assert shape(queued(agent)) == [("pcm", b"\x01\x00" * 4), ("pcm", b"\x02\x00" * 4), ("end", None)]
    assert audio_count("audio") == before + 1
    # no tools are not offered in a way that breaks the request: the ask tool is on offer
    assert audio.requests[0][1][0]["function"]["name"] == "ask_assistant"


@pytest.mark.asyncio
async def test_transcript_is_held_until_audio_exists_and_first_audio_latency_is_observed():
    def count():
        return next(
            s.value
            for m in metrics.STAGE_SECONDS.collect()
            for s in m.samples
            if s.name.endswith("_count") and s.labels.get("stage") == "audio_first_audio"
        )

    before = count()
    agent = make(FakeAudio([Transcript("Hi"), Pcm(b"\x00\x00")]))
    assert await run(agent) == ["Hi"]
    assert count() == before + 1


@pytest.mark.asyncio
async def test_the_request_has_the_persona_the_rules_and_the_history():
    audio = FakeAudio([Transcript("Ok"), Pcm(b"\x00\x00")])
    agent = make(audio)
    await run(agent, ("user", "hello"), ("assistant", "Hi!"), ("user", "[phone-system] You placed this call."))
    system, *rest = audio.requests[0][0]
    assert system["role"] == "system" and system["content"].startswith("You are Test.") and RULES in system["content"]
    assert [m["content"] for m in rest] == ["hello", "Hi!", "[phone-system] You placed this call."]


# ---- ask_assistant -------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_tool_call_asks_the_inner_brain_and_the_second_request_carries_the_result():
    audio = FakeAudio([ASK], [Transcript("Yes, it finished."), Pcm(b"\x07\x00" * 8)])
    inner = Inner("The backup finished at noon.")
    agent = make(audio, inner)
    agent.language = "en"
    before = audio_count("tool")
    assert await run(agent, ("user", "did the backup finish?")) == ["Yes, it finished."]
    # the inner brain gets exactly what the cascade sends: a one-turn history with the question
    assert inner.seen == [([Turn("user", "Did the backup finish?")], "c", 1, "en")]
    first, second = audio.requests
    assert [m["role"] for m in second[0]][-2:] == ["assistant", "tool"]
    assert second[0][-2]["tool_calls"][0]["function"]["name"] == "ask_assistant"
    assert second[0][-1] == {"role": "tool", "tool_call_id": "call_1", "content": "The backup finished at noon."}
    assert [k for k, _ in queued(agent)] == ["pcm", "end"]
    assert audio_count("tool") == before + 1


@pytest.mark.asyncio
async def test_a_filler_is_queued_while_the_inner_brain_works_and_before_the_answers_audio():
    audio = FakeAudio([ASK], [Transcript("Done."), Pcm(b"\x07\x00" * 8)])
    agent = make(audio, Inner(delay=0.2))
    fillers = metrics.FILLERS.labels(kind="think")._value.get()
    assert await run(agent) == ["Done."]  # the filler is not transcript: it never reaches the chat history
    assert shape(queued(agent)) == [
        ("tts", "Hmm, let me think. "),
        ("tts", "<flush>"),
        ("pcm", b"\x07\x00" * 8),
        ("end", None),
    ]
    assert metrics.FILLERS.labels(kind="think")._value.get() == fillers + 1


@pytest.mark.asyncio
async def test_a_second_progress_line_follows_the_think_line_on_a_long_wait():
    agent = make(
        FakeAudio([ASK], [Pcm(b"\x00\x00")]),
        Inner(delay=0.3),
        AGENT_PROGRESS_AFTER_S=0.05,
        AGENT_MSG_PROGRESS="Still checking.",
    )
    await run(agent)
    texts = [v for k, v in queued(agent) if k == "tts" and isinstance(v, str)]
    assert texts == ["Hmm, let me think. ", "Still checking. "]


@pytest.mark.asyncio
async def test_a_slow_inner_brain_times_out_into_the_apology_and_no_second_request():
    audio = FakeAudio([ASK])
    agent = make(audio, Inner(delay=5), AGENT_BRAIN_TIMEOUT_S=0.1, AGENT_ACK_AFTER_S=0)
    before = audio_count("error")
    assert await run(agent) == ["Sorry!"]
    assert shape(queued(agent)) == [("tts", "Sorry!"), ("end", None)]
    assert len(audio.requests) == 1
    assert audio_count("error") == before + 1


@pytest.mark.asyncio
async def test_a_failing_inner_brain_is_the_apology_too():
    agent = make(FakeAudio([ASK]), Inner(fail=True), AGENT_ACK_AFTER_S=0)
    assert await run(agent) == ["Sorry!"]


@pytest.mark.asyncio
async def test_the_inner_brain_is_cancelled_when_the_turn_is_interrupted():
    started, cancelled = asyncio.Event(), asyncio.Event()

    class Hangs(Inner):
        async def reply(self, history, *, call_id, turn_id, language):
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise
            yield ""

    agent = make(FakeAudio([ASK]), Hangs(), AGENT_ACK_AFTER_S=0)
    gen = agent.llm_node(chat_ctx(("user", "hi")), None, None)
    task = asyncio.ensure_future(gen.__anext__())
    await asyncio.wait_for(started.wait(), 1)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    await gen.aclose()
    assert cancelled.is_set()
    assert not agent._channels  # nothing left to play


# ---- fallback to the cascade ---------------------------------------------------------


@pytest.mark.asyncio
async def test_an_http_error_before_audio_is_answered_by_the_text_brain_through_tts():
    inner = Inner("From the text brain.")
    agent = make(FakeAudio(failing("audio request failed: HTTP 401")), inner, AGENT_ACK_AFTER_S=0)
    before = audio_count("fallback")
    assert await run(agent, ("user", "hello")) == ["From the text brain."]
    assert shape(queued(agent)) == [("tts", "From the text brain."), ("end", None)]
    assert inner.seen[0][0] == [Turn("user", "hello")] and inner.seen[0][2] == 1  # the cascade's own request
    assert audio_count("fallback") == before + 1


@pytest.mark.asyncio
async def test_no_first_audio_within_the_timeout_falls_back():
    agent = make(FakeAudio([5.0, Pcm(b"\x00\x00")]), Inner("Cascade."), AGENT_AUDIO_TIMEOUT_S=0.05, AGENT_ACK_AFTER_S=0)
    assert await run(agent) == ["Cascade."]


@pytest.mark.asyncio
async def test_a_tool_call_within_the_timeout_is_not_a_timeout_even_if_the_answer_takes_longer():
    audio = FakeAudio([0.04, ASK], [0.04, Pcm(b"\x00\x00")])
    agent = make(audio, Inner(delay=0.15), AGENT_AUDIO_TIMEOUT_S=0.08, AGENT_ACK_AFTER_S=0)
    await run(agent)
    assert [k for k, _ in queued(agent)] == ["pcm", "end"]


@pytest.mark.asyncio
async def test_a_text_only_answer_without_audio_counts_as_a_failure_and_its_text_is_dropped():
    agent = make(FakeAudio([Transcript("words only")]), Inner("Cascade."), AGENT_ACK_AFTER_S=0)
    assert await run(agent) == ["Cascade."]


@pytest.mark.asyncio
async def test_a_failure_after_the_inner_brain_answered_speaks_that_answer_instead_of_asking_again():
    inner = Inner("It finished.")
    agent = make(FakeAudio([ASK], failing()), inner, AGENT_ACK_AFTER_S=0)
    assert await run(agent) == ["It finished."]
    assert len(inner.seen) == 1  # not run again by the cascade
    assert shape(queued(agent)) == [("tts", "It finished."), ("end", None)]


@pytest.mark.asyncio
async def test_after_three_consecutive_failures_the_call_stays_on_the_cascade():
    audio = FakeAudio(failing(), failing(), failing(), [Pcm(b"\x00\x00")])
    inner = Inner("Cascade.")
    agent = make(audio, inner, AGENT_ACK_AFTER_S=0)
    for _ in range(3):
        assert await run(agent) == ["Cascade."]
    assert len(audio.requests) == 3
    assert await run(agent) == ["Cascade."]
    assert len(audio.requests) == 3  # the fourth turn never touched the audio model
    assert not agent._channels  # a cascade turn leaves no channel for a later say() to claim


@pytest.mark.asyncio
async def test_a_good_turn_resets_the_failure_count():
    audio = FakeAudio(failing(), failing(), [Pcm(b"\x00\x00")], failing(), failing(), [Pcm(b"\x00\x00")])
    agent = make(audio, Inner("Cascade."), AGENT_ACK_AFTER_S=0)
    for _ in range(6):
        await run(agent)
    assert len(audio.requests) == 6


@pytest.mark.asyncio
async def test_a_failure_after_audio_began_ends_the_turn_quietly_and_does_not_count():
    audio = FakeAudio([Transcript("Half a"), Pcm(b"\x01\x00"), AudioError("dropped")])
    inner = Inner("never used")
    agent = make(audio, inner)
    before = audio_count("error")
    assert await run(agent) == ["Half a"]
    assert [k for k, _ in queued(agent)] == ["pcm", "end"]
    assert not inner.seen and agent._failures == 0
    assert audio_count("error") == before + 1


# ---- the key stays out of logs and errors --------------------------------------------


@pytest.mark.asyncio
async def test_a_bad_key_falls_back_and_the_key_is_in_no_log_line(caplog):
    caplog.set_level(logging.DEBUG)
    turn = audio_turn(lambda r: httpx.Response(401, text=f"invalid key {KEY}"))
    agent = AudioVoiceAgent(
        audio=turn,
        persona=PersonaCache(default="p", ttl_s=1),
        brain=Inner("Cascade."),
        settings=_settings(AGENT_ACK_AFTER_S=0),
        call_id="c",
    )
    assert await run(agent) == ["Cascade."]
    assert "HTTP 401" in caplog.text and KEY not in caplog.text


# ---- interruption closes the stream ---------------------------------------------------


@pytest.mark.asyncio
async def test_interrupting_llm_node_closes_the_http_stream_and_drains_the_queue():
    chunk = sse(delta(audio={"data": b64(b"\x01\x00" * 6), "transcript": "Hi "}), done=False)
    body = Pieces(chunk, hang=True)
    agent = AudioVoiceAgent(
        audio=audio_turn(lambda r: httpx.Response(200, stream=body)),
        persona=PersonaCache(default="p", ttl_s=1),
        brain=Inner(),
        settings=_settings(),
        call_id="c",
    )
    gen = agent.llm_node(chat_ctx(("user", "hi")), None, None)
    channel_text = await gen.__anext__()
    assert channel_text == "Hi "
    channel = agent._channels[0]
    await gen.aclose()  # LiveKit closes the node on a barge-in
    assert body.closed
    assert not agent._channels
    assert [channel.queue.get_nowait()] == [("end", None)]  # drained: only the end marker is left


# ---- tts_node ------------------------------------------------------------------------


async def text_stream(*pieces, seen=None):
    for p in pieces:
        yield p
    if seen is not None:
        seen.append("drained")


def test_frame_builder_makes_20ms_24khz_mono_frames_whatever_the_chunk_sizes():
    fb = FrameBuilder()
    frames = fb.push(b"\x01\x00" * 100) + fb.push(b"\x01\x00" * 500) + fb.push(b"\x01")
    assert len(frames) == 1 and (frames[0].sample_rate, frames[0].num_channels) == (24000, 1)
    assert frames[0].samples_per_channel == 480 and frames[0].duration == pytest.approx(0.02)
    frames += fb.push(b"\x00\x00" * 400)
    tail = fb.flush()
    assert [f.samples_per_channel for f in tail] == [40]  # 1000 samples in all; the odd trailing byte is dropped
    assert sum(f.samples_per_channel for f in frames + tail) == 1000


@pytest.mark.asyncio
async def test_tts_node_plays_the_queued_pcm_as_24khz_frames_and_drains_the_text():
    agent = make(FakeAudio())
    channel = audio_agent.TurnChannel()
    agent._channels.append(channel)
    pcm = b"\x01\x00" * 1200  # 50 ms
    channel.put("pcm", pcm[:1000])
    channel.put("pcm", pcm[1000:])
    channel.put("end")
    drained: list[str] = []
    frames = [f async for f in agent.tts_node(text_stream("the transcript", seen=drained), None)]
    assert all(isinstance(f, rtc.AudioFrame) and f.sample_rate == 24000 and f.num_channels == 1 for f in frames)
    assert [f.samples_per_channel for f in frames] == [480, 480, 240]
    assert b"".join(bytes(f.data) for f in frames) == pcm
    await asyncio.sleep(0)
    assert agent._channels == type(agent._channels)()  # claimed


@pytest.mark.asyncio
async def test_tts_node_synthesizes_tts_items_and_plays_pcm_in_order(monkeypatch):
    spoken: list[list] = []

    async def fake_tts(self, text, model_settings):
        spoken.append([t async for t in text])
        yield rtc.AudioFrame(b"\x00\x00" * 480, 24000, 1, 480)

    monkeypatch.setattr(worker.VoiceAgent, "tts_node", fake_tts)
    agent = make(FakeAudio())
    channel = audio_agent.TurnChannel()
    agent._channels.append(channel)
    flush = FlushSentinel()
    channel.put("tts", "Hmm, let me think. ")
    channel.put("tts", flush)
    channel.put("pcm", b"\x05\x00" * 480)
    channel.put("tts", "And a closing line.")
    channel.put("end")
    frames = [f async for f in agent.tts_node(text_stream("ignored transcript"), None)]
    assert spoken == [["Hmm, let me think. ", flush], ["And a closing line."]]
    assert len(frames) == 3  # tts frame, the pcm frame, tts frame
    assert bytes(frames[1].data) == b"\x05\x00" * 480  # the model's audio sat between the two lines


@pytest.mark.asyncio
async def test_tts_node_without_a_turn_channel_is_the_plain_tts(monkeypatch):
    """A greeting, an outbound opening (session.say) or a cascade call has no channel."""
    received: list[str] = []

    async def fake_tts(self, text, model_settings):
        received.extend([t async for t in text])
        yield rtc.AudioFrame(b"\x00\x00" * 480, 24000, 1, 480)

    monkeypatch.setattr(worker.VoiceAgent, "tts_node", fake_tts)
    agent = make(FakeAudio())
    frames = [f async for f in agent.tts_node(text_stream("Hi, I'm listening."), None)]
    assert received == ["Hi, I'm listening."] and len(frames) == 1


@pytest.mark.asyncio
async def test_interrupting_tts_node_releases_the_channel():
    agent = make(FakeAudio())
    channel = audio_agent.TurnChannel()
    agent._channels.append(channel)
    channel.put("pcm", b"\x01\x00" * 2000)  # never ends: llm_node is still producing
    gen = agent.tts_node(text_stream("x"), None)
    await gen.__anext__()
    await gen.aclose()
    assert [channel.queue.get_nowait()] == [("end", None)]


@pytest.mark.asyncio
async def test_the_stale_channel_of_a_turn_that_never_spoke_is_not_stolen_by_a_later_say():
    agent = make(FakeAudio([Pcm(b"\x00\x00")], [Pcm(b"\x00\x00")]))
    await run(agent)  # no tts_node ever ran for this turn
    await run(agent)  # the next turn replaces it
    assert len(agent._channels) == 1
