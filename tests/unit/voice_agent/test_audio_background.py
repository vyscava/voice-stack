"""An ask that outlasts the ask timeout: it keeps running, a repeat ask joins it, its answer is told later.

The call this reproduces: a crew request (Chronos querying GitLab, 163 s) hit the 45 s ask timeout, the
apology was said and the request abandoned, then the caller's next turn made the model ask again: a fresh
request with its own think and progress lines ("still checking" after "I can't reach my brain").
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from core.settings import Settings
from tests.unit.voice_agent.audio_fakes import FakeAudio, failing
from tests.unit.voice_agent.test_audio_agent import ASK, Inner, make, queued, run
from voice_agent import audio_agent, metrics
from voice_agent.audio_agent import LATE_ANSWER, LATE_FAILURE, PENDING_RESULT, AudioVoiceAgent
from voice_agent.audio_brain import Pcm, ToolCall, Transcript

SAY = [Transcript("Chronos is still on it."), Pcm(b"\x00\x00")]
OTHER = ToolCall("call_2", "ask_assistant", json.dumps({"question": "What MRs did Chronos do?"}))

SLOW = {
    "AGENT_AUDIO_ASK_TIMEOUT_S": 0.1,
    "AGENT_AUDIO_ASK_BACKGROUND_S": 5.0,
    "AGENT_PROGRESS_AFTER_S": 0.02,
    "AGENT_MSG_PROGRESS": "Still checking.",
}


def count(outcome):
    return metrics.BACKGROUND_ASKS.labels(outcome=outcome)._value.get()


def lines(agent):
    return [v for k, v in queued(agent) if k == "tts" and isinstance(v, str)]


class Session:
    """The bits of AgentSession a late delivery uses."""

    def __init__(self, user_state="listening", agent_state="listening"):
        self.user_state, self.agent_state, self.replies = user_state, agent_state, 0

    def generate_reply(self):
        self.replies += 1


@pytest.fixture
def session(monkeypatch):
    fake = Session()
    monkeypatch.setattr(AudioVoiceAgent, "session", property(lambda self: fake))
    return fake


class Gate(Inner):
    """An inner brain that answers when released (or never), recording a cancellation."""

    def __init__(self, text="Chronos merged three MRs today."):
        super().__init__(text)
        self.release, self.cancelled = asyncio.Event(), asyncio.Event()

    async def reply(self, history, *, call_id, turn_id, language):
        self.seen.append((history, call_id, turn_id, language))
        try:
            await self.release.wait()
        except asyncio.CancelledError:
            self.cancelled.set()
            raise
        yield self.text


async def settle(agent):
    """Let a background watcher and the delivery it starts finish."""
    for _ in range(50):
        await asyncio.sleep(0.01)
        if agent._background is None and (agent._delivery is None or agent._delivery.done()):
            return


# ---- the timeout hands the ask to the background -----------------------------------------


@pytest.mark.asyncio
async def test_a_timed_out_ask_is_not_the_apology_and_says_no_line_after_the_timeout(session):
    inner = Gate()
    audio = FakeAudio([ASK], SAY)
    agent = make(audio, inner, **SLOW)
    started = count("started")
    out = await run(agent)
    assert "Sorry!" not in out and out[-1] == "Chronos is still on it."
    # the model is told the request goes on and says so itself: no apology, no "can't reach my brain"
    assert audio.requests[1][0][-1] == {"role": "tool", "tool_call_id": "call_1", "content": PENDING_RESULT}
    said = lines(agent)
    assert said[0] == "Hmm, let me think. " and "Sorry!" not in said
    assert agent._background is not None and not inner.cancelled.is_set()  # still running, not abandoned
    assert count("started") == started + 1
    # time passes with the request still out: nothing else is queued for that turn
    await asyncio.sleep(0.3)
    assert lines(agent) == [] and len(inner.seen) == 1
    await agent.aclose()


@pytest.mark.asyncio
async def test_a_repeat_ask_while_one_is_pending_starts_no_request_and_says_no_filler(session):
    inner = Gate()
    audio = FakeAudio([ASK], SAY, [OTHER], [Transcript("Still waiting on Chronos."), Pcm(b"\x00\x00")])
    agent = make(audio, inner, **SLOW)
    await run(agent)
    queued(agent)
    repeats = count("repeat")
    out = await run(agent, ("user", "any news?"))
    assert out == ["Still waiting on Chronos."]
    assert len(inner.seen) == 1  # the pending request is the only one: no second wait behind it
    result = audio.requests[3][0][-1]["content"]
    assert "still running" in result and "Did the backup finish?" in result
    assert lines(agent) == []  # no think line, no progress line
    assert count("repeat") == repeats + 1
    await agent.aclose()


@pytest.mark.asyncio
async def test_interrupting_the_turn_after_the_timeout_leaves_the_background_request_running(session):
    inner = Gate()
    agent = make(FakeAudio([ASK], [Transcript("Still on it."), 5.0]), inner, **SLOW)
    gen = agent.llm_node(SimpleNamespace(items=[SimpleNamespace(role="user", text_content="hi")]), None, None)
    out = []
    while agent._background is None:  # until the ask is handed to the background
        out.append(await asyncio.wait_for(gen.__anext__(), 2))
    task = asyncio.ensure_future(gen.__anext__())
    await asyncio.sleep(0.05)
    task.cancel()  # the caller barges in while the model says it is pending
    await asyncio.gather(task, return_exceptions=True)
    await gen.aclose()
    assert agent._background is not None and not inner.cancelled.is_set()
    inner.release.set()
    await settle(agent)
    assert agent._background is None and session.replies == 1  # told later all the same


@pytest.mark.asyncio
async def test_a_session_closing_during_the_delivery_wait_raises_nothing(monkeypatch):
    class Closing(Session):
        def generate_reply(self):
            raise RuntimeError("AgentSession is closing")

    fake = Closing()
    monkeypatch.setattr(AudioVoiceAgent, "session", property(lambda self: fake))
    inner = Gate()
    agent = make(FakeAudio([ASK], SAY), inner, **SLOW)
    await run(agent)
    inner.release.set()
    await settle(agent)
    assert agent._delivery.done() and agent._delivery.exception() is None


# ---- the late answer ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_late_answer_starts_a_turn_that_reads_it_as_its_own_tool_round(session):
    inner = Gate()
    audio = FakeAudio([ASK], SAY, [Transcript("Chronos merged three."), Pcm(b"\x00\x00")])
    agent = make(audio, inner, **SLOW)
    await run(agent)
    answered = count("answered")
    inner.release.set()
    await settle(agent)
    assert session.replies == 1 and count("answered") == answered + 1
    assert agent._background is None
    # the turn LiveKit starts for that reply: the answer is the result of an ask_assistant call
    out = await run(agent, ("user", "what were the latest MRs?"), ("assistant", "Chronos is still on it."))
    assert out == ["Chronos merged three."]
    call, result = audio.requests[2][0][-2:]
    assert call["tool_calls"][0]["function"] == {
        "name": "ask_assistant",
        "arguments": json.dumps({"question": "Did the backup finish?"}),
    }
    assert result == {
        "role": "tool",
        "tool_call_id": call["tool_calls"][0]["id"],
        "content": LATE_ANSWER.format(answer="Chronos merged three MRs today."),
    }
    assert agent._late == []  # told: no later turn repeats it


@pytest.mark.asyncio
async def test_a_turn_that_fails_before_audio_keeps_the_late_answer_for_the_next(session):
    inner = Gate()
    audio = FakeAudio([ASK], SAY, failing(), [Transcript("Three MRs."), Pcm(b"\x00\x00")])
    agent = make(audio, inner, **SLOW)
    await run(agent)
    inner.release.set()
    await settle(agent)
    await run(agent)  # no audio: the text brain answers, the caller never heard the late answer
    assert len(agent._late) == 1
    await run(agent)
    assert audio.requests[3][0][-1]["content"].startswith("The answer to the earlier request")
    assert agent._late == []


@pytest.mark.asyncio
async def test_the_delivery_waits_for_the_caller_to_stop_talking(session):
    session.user_state = "speaking"
    inner = Gate()
    agent = make(FakeAudio([ASK], SAY), inner, **SLOW)
    await run(agent)
    inner.release.set()
    await asyncio.sleep(0.4)
    assert session.replies == 0  # never over the caller
    session.user_state = "listening"
    await settle(agent)
    assert session.replies == 1


@pytest.mark.asyncio
async def test_a_background_ask_past_its_deadline_is_cancelled_and_told_as_failed(session):
    inner = Gate()
    agent = make(FakeAudio([ASK], SAY), inner, **{**SLOW, "AGENT_AUDIO_ASK_BACKGROUND_S": 0.3})
    expired = count("expired")
    await run(agent)
    await asyncio.wait_for(inner.cancelled.wait(), 2)
    await settle(agent)
    assert agent._late == [("Did the backup finish?", LATE_FAILURE.format(why="it took too long"))]
    assert count("expired") == expired + 1 and session.replies == 1


@pytest.mark.asyncio
async def test_a_background_ask_that_errors_is_told_as_failed(session):
    class Fails(Gate):
        async def reply(self, history, *, call_id, turn_id, language):
            await self.release.wait()
            raise RuntimeError("peer down")
            yield ""

    inner = Fails()
    agent = make(FakeAudio([ASK], SAY), inner, **SLOW)
    await run(agent)
    inner.release.set()
    await settle(agent)
    assert agent._late == [("Did the backup finish?", LATE_FAILURE.format(why="the assistant hit an error"))]


# ---- the call ends -----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_hanging_up_cancels_the_background_request_and_tells_nothing(session):
    inner = Gate()
    agent = make(FakeAudio([ASK], SAY), inner, **SLOW)
    cancelled = count("cancelled")
    await run(agent)
    await agent.aclose()
    assert inner.cancelled.is_set() and count("cancelled") == cancelled + 1
    assert session.replies == 0 and agent._late == []
    await asyncio.sleep(0.05)
    assert session.replies == 0


@pytest.mark.asyncio
async def test_an_ask_that_times_out_after_hangup_leaves_no_request_behind(session):
    inner = Gate()
    agent = make(FakeAudio([ASK]), inner, **SLOW)
    await agent.aclose()  # the shutdown callback can run before a turn still in flight finishes
    assert (await run(agent))[-1] == "Sorry!"
    assert inner.cancelled.is_set() and agent._background is None


@pytest.mark.asyncio
async def test_build_audio_agent_closes_the_background_with_the_call(monkeypatch):
    s = Settings(AGENT_BRAIN="audio", AGENT_ACK_AFTER_S=0, **SLOW)
    inner = Gate()
    agent, close = audio_agent.build_audio_agent(s, brain=inner, call_id="c")
    agent._audio = FakeAudio([ASK], SAY)
    await run(agent)
    await close()
    assert inner.cancelled.is_set()


@pytest.mark.asyncio
async def test_with_no_background_the_timeout_is_still_the_apology():
    inner = Gate()
    agent = make(FakeAudio([ASK]), inner, **{**SLOW, "AGENT_AUDIO_ASK_BACKGROUND_S": 0})
    assert (await run(agent))[-1] == "Sorry!"
    assert inner.cancelled.is_set() and agent._background is None


@pytest.mark.asyncio
async def test_an_interrupted_ask_before_the_timeout_is_still_cancelled():
    inner = Gate()
    agent = make(FakeAudio([ASK]), inner, **{**SLOW, "AGENT_AUDIO_ASK_TIMEOUT_S": 5})
    gen = agent.llm_node(SimpleNamespace(items=[SimpleNamespace(role="user", text_content="hi")]), None, None)
    task = asyncio.ensure_future(gen.__anext__())
    await asyncio.sleep(0.05)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    await gen.aclose()
    assert inner.cancelled.is_set() and agent._background is None


# ---- settings ----------------------------------------------------------------------------


def test_the_background_default_and_its_compose_passthrough():
    from tests.unit.voice_agent.test_deploy_compose import _agent_environment

    assert Settings().AGENT_AUDIO_ASK_BACKGROUND_S == 240.0
    assert _agent_environment()["AGENT_AUDIO_ASK_BACKGROUND_S"] == "${AGENT_AUDIO_ASK_BACKGROUND_S:-240}"


@pytest.mark.asyncio
async def test_a_nats_ask_brain_times_out_after_the_background_deadline_not_the_ask_timeout():
    from tests.unit.voice_agent.test_audio_round3 import SlowPeer
    from voice_agent.brains import NatsBrain

    peer = SlowPeer()
    s = Settings(AGENT_BRAIN="audio", AGENT_BRAIN_INNER="nats", AGENT_AUDIO_ASK_TIMEOUT_S=45, AGENT_ACK_AFTER_S=0)
    agent, _close = audio_agent.build_audio_agent(s, brain=NatsBrain(agent=peer, timeout_s=12), call_id="c")
    agent._audio = FakeAudio([ASK], [Pcm(b"\x00\x00")])
    await run(agent)
    ((_, timeout_s),) = peer.calls
    assert timeout_s == 245.0  # a NATS request that dies at 50 s would kill the background ask
