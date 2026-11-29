"""Background asks and their late answers.

An ask past the ask timeout keeps running and its answer is told later, in a turn of the agent's own:

* call 3: a crew request outlasted the 45 s timeout, was abandoned with an apology, and asked again;
* call 4: the answer came back while the caller asked something else. It rode on that turn, the model answered
  only the new question, and "the turn's audio started" counted it as told: it was never said;
* the same call: a second, unrelated question was refused as "still pending" (one ask at a time).
"""

from __future__ import annotations

import asyncio
import json
import logging
from types import SimpleNamespace

import pytest

from core.settings import Settings
from tests.unit.voice_agent.audio_fakes import FakeAudio, chat_ctx, failing
from tests.unit.voice_agent.test_audio_agent import ASK, Inner, make, queued, run
from voice_agent import audio_agent, metrics
from voice_agent.audio_agent import BUSY_RESULT, PENDING_RESULT, AudioVoiceAgent
from voice_agent.audio_brain import Pcm, ToolCall, Transcript
from voice_agent.audio_late import LATE_FAILURE, LateAnswer, MissedAnswers, caller_key, display_caller, same_question

CALLER = "ST_trunk/+15550100"

SAY = [Transcript("Chronos is still on it."), Pcm(b"\x00\x00")]
TOLD = [Transcript("Chronos merged three."), Pcm(b"\x00\x00")]
SAME = ToolCall("call_2", "ask_assistant", json.dumps({"question": "did the backup finish"}))
IRIS = ToolCall("call_3", "ask_assistant", json.dumps({"question": "What is Iris main working on?"}))
HESTIA = ToolCall("call_4", "ask_assistant", json.dumps({"question": "Ask Hestia about the lights."}))

SLOW = {
    "AGENT_AUDIO_ASK_TIMEOUT_S": 0.1,
    "AGENT_AUDIO_ASK_BACKGROUND_S": 5.0,
    "AGENT_PROGRESS_AFTER_S": 0.02,
    "AGENT_MSG_PROGRESS": "Still checking.",
}


def count(outcome):
    return metrics.BACKGROUND_ASKS.labels(outcome=outcome)._value.get()


def states(state):
    return metrics.LATE_ANSWERS.labels(state=state)._value.get()


def lines(agent):
    return [v for k, v in queued(agent) if k == "tts" and isinstance(v, str)]


class Gate(Inner):
    """An inner brain that answers each question when released (or never), recording sessions and cancels."""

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


class Handle:
    """A LiveKit SpeechHandle as the delivery loop uses it."""

    def __init__(self):
        self.interrupted, self._done = False, asyncio.Event()

    async def wait_for_playout(self):
        await self._done.wait()


class Session:
    """The bits of AgentSession a delivery uses. With ``agent`` set, generate_reply runs the reply's
    llm_node the way LiveKit does: in a task whose speech-handle context variable is the reply's handle."""

    def __init__(self):
        self.user_state, self.agent_state, self.agent = "listening", "listening", None
        self.replies, self.turns, self.interrupt, self.cut_playout = 0, [], 0, 0
        self.before_turn = None  # runs as the reply's turn starts: what LiveKit's queue lets happen meanwhile

    def generate_reply(self):
        self.replies += 1
        handle = Handle()
        if self.agent is None:
            handle._done.set()
        else:
            asyncio.ensure_future(self._turn(handle))
        return handle

    async def _turn(self, handle):
        from livekit.agents.voice.agent_activity import _SpeechHandleContextVar

        _SpeechHandleContextVar.set(handle)
        if self.before_turn is not None:
            self.before_turn()
        gen = self.agent.llm_node(chat_ctx(("user", "hi"), ("assistant", "Chronos is still on it.")), None, None)
        try:
            if self.interrupt:  # the caller cuts in once the turn has begun to speak
                self.interrupt -= 1
                self.turns.append([await gen.__anext__()])
                handle.interrupted = True
                await gen.aclose()
            else:
                self.turns.append([c async for c in gen])
                if self.cut_playout:  # all of it generated, but the caller cut in while it played
                    self.cut_playout -= 1
                    handle.interrupted = True
        finally:
            handle._done.set()


@pytest.fixture
def session(monkeypatch):
    fake = Session()
    monkeypatch.setattr(AudioVoiceAgent, "session", property(lambda self: fake))
    return fake


def agent_with(session, audio, inner, **kw):
    agent = make(audio, inner, **{**SLOW, **kw})
    agent._missed = MissedAnswers()  # not the process-wide store
    session.agent = agent
    return agent


async def settle(agent):
    """Let the background watchers and the delivery they start finish."""
    for _ in range(100):
        await asyncio.sleep(0.01)
        watching = any(a.watcher is not None and not a.watcher.done() for a in agent._asks)
        if not watching and (agent._delivery is None or agent._delivery.done()):
            return


# ---- the timeout hands the ask to the background -----------------------------------------


@pytest.mark.asyncio
async def test_a_timed_out_ask_is_not_the_apology_and_says_no_line_after_the_timeout(session):
    inner = Gate()
    audio = FakeAudio([ASK], SAY)
    agent = agent_with(session, audio, inner)
    started = count("started")
    out = await run(agent)
    assert "Sorry!" not in out and out[-1] == "Chronos is still on it."
    assert audio.requests[1][0][-1] == {"role": "tool", "tool_call_id": "call_1", "content": PENDING_RESULT}
    said = lines(agent)
    assert said[0] == "Hmm, let me think. " and "Sorry!" not in said
    assert len(agent._asks) == 1 and not inner.cancelled.is_set()  # still running, not abandoned
    assert count("started") == started + 1
    await asyncio.sleep(0.3)
    assert lines(agent) == [] and len(inner.seen) == 1
    await agent.aclose()


# ---- concurrent asks ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_same_question_again_joins_the_running_request(session):
    inner = Gate()
    audio = FakeAudio([ASK], SAY, [SAME], [Transcript("Still on it."), Pcm(b"\x00\x00")])
    agent = agent_with(session, audio, inner)
    await run(agent)
    queued(agent)
    repeats = count("repeat")
    assert await run(agent, ("user", "did the backup finish?")) == ["Still on it."]
    assert len(inner.seen) == 1  # no second request for the same question
    assert "already running" in audio.requests[3][0][-1]["content"]
    assert lines(agent) == []  # no think line, no progress line
    assert count("repeat") == repeats + 1
    await agent.aclose()


@pytest.mark.asyncio
async def test_a_different_question_runs_at_once_on_its_own_session(session):
    inner = Gate()
    audio = FakeAudio([ASK], SAY, [IRIS], [Transcript("Iris says…"), Pcm(b"\x00\x00")])
    agent = agent_with(session, audio, inner)
    await run(agent)  # the first ask goes to the background on the call's session
    second = asyncio.ensure_future(run(agent, ("user", "what is Iris working on?")))
    for _ in range(50):
        await asyncio.sleep(0.01)
        if len(inner.seen) == 2:
            break
    sessions = [call_id for _, call_id, _, _ in inner.seen]
    assert sessions[0] == "c" and sessions[1].startswith("c-a") and sessions[1] != "c"
    inner.release.set()
    assert (await second)[-1] == "Iris says…"
    await agent.aclose()


@pytest.mark.asyncio
async def test_a_question_after_the_call_session_is_free_uses_it_again(session):
    inner = Inner("Done.")
    audio = FakeAudio([ASK], [Pcm(b"\x00\x00")], [IRIS], [Pcm(b"\x00\x00")])
    agent = agent_with(session, audio, inner, AGENT_AUDIO_ASK_TIMEOUT_S=5)
    await run(agent)
    await run(agent)
    assert [call_id for _, call_id, _, _ in inner.seen] == ["c", "c"]  # one at a time: the conversation's session


@pytest.mark.asyncio
async def test_more_than_three_asks_in_flight_are_refused_without_a_request(session):
    inner = Gate()
    agent = agent_with(session, FakeAudio([HESTIA], [Pcm(b"\x00\x00")]), inner)
    for n in range(3):
        agent._asks.append(audio_agent._Ask(f"unrelated question number {n} zz{n}", f"c-a{n}", n))
    busy = count("busy")
    await run(agent)
    assert inner.seen == [] and agent._audio.requests[1][0][-1]["content"] == BUSY_RESULT
    assert count("busy") == busy + 1


def test_same_question_matches_rephrasings_and_not_other_targets():
    assert same_question("What are Chronos's latest MRs?", "what are chronos latest MRs")
    assert same_question("Can you tell me the latest MRs Chronos worked on?", "What were the latest MRs Chronos did?")
    assert not same_question("What are Chronos's latest MRs?", "What is Iris currently working on?")
    assert not same_question("Ask Hestia about the lights.", "Ask Chronos about the lights in the kitchen tonight.")
    # the same wording about another agent, project or time window is another question
    assert not same_question("What are Chronos's latest MRs?", "What are Hestia's latest MRs?")
    assert not same_question("What are Chronos's MRs this week?", "What are Chronos's MRs last month?")
    assert not same_question("Chronos's latest MRs on kb-evaluator?", "Chronos's latest MRs on voice-stack?")


# ---- delivery: only in a turn of our own --------------------------------------------------


@pytest.mark.asyncio
async def test_an_answer_landing_while_the_caller_asks_something_else_is_told_in_its_own_turn(session):
    """Call 4: the late answer must not ride on the caller's turn and be dropped unsaid."""
    inner = Gate()
    audio = FakeAudio([ASK], SAY, [Transcript("Iris has nothing open."), Pcm(b"\x00\x00")], TOLD)
    agent = agent_with(session, audio, inner)
    await run(agent)
    session.user_state = "speaking"  # the caller is asking something else as the answer lands
    inner.release.set()
    await asyncio.sleep(0.05)
    assert len(agent._late) == 1 and session.replies == 0
    # the caller's turn: nothing late in its request, and the answer is still queued after it
    await run(agent, ("user", "what is Iris working on?"))
    assert all("earlier request" not in str(m.get("content")) for m in audio.requests[2][0])
    assert len(agent._late) == 1
    session.user_state = "listening"
    played = states("played")
    await settle(agent)
    assert session.replies == 1 and session.turns == [["Chronos merged three."]]
    late_call, late_result = audio.requests[3][0][-2:]
    assert late_call["tool_calls"][0]["function"]["arguments"] == json.dumps({"question": "Did the backup finish?"})
    assert late_result["content"].startswith("The answer to the earlier request arrived just now")
    assert "Chronos merged three MRs today." in late_result["content"]
    assert agent._late == [] and states("played") == played + 1


@pytest.mark.asyncio
async def test_an_answer_landing_as_the_delivery_turn_starts_is_told_once(session):
    inner = Gate()
    audio = FakeAudio([ASK], SAY, TOLD, TOLD)
    agent = agent_with(session, audio, inner)
    second = LateAnswer("And the lights?", ask_no=9, answer="The lights are off.")
    session.before_turn = lambda: (agent._late.append(second), setattr(session, "before_turn", None))
    await run(agent)
    inner.release.set()
    await settle(agent)
    # the first delivery turn carried both: neither is told again
    told = [m["content"] for m in audio.requests[2][0] if m.get("role") == "tool"]
    assert len(told) == 2 and session.replies == 1 and agent._late == []


@pytest.mark.asyncio
async def test_an_answer_landing_after_the_delivery_turn_took_its_items_is_told_next(session):
    inner = Gate()
    audio = FakeAudio([ASK], SAY, TOLD, TOLD)
    agent = agent_with(session, audio, inner)
    second = LateAnswer("And the lights?", ask_no=9, answer="The lights are off.")

    async def later():
        await asyncio.sleep(0)
        agent._late.append(second)

    session.before_turn = lambda: (asyncio.ensure_future(later()), setattr(session, "before_turn", None))
    await run(agent)
    inner.release.set()
    await settle(agent)
    assert session.replies == 2 and agent._late == []  # each told once, in its own delivery turn
    assert "The lights are off." in audio.requests[3][0][-1]["content"]


@pytest.mark.asyncio
async def test_on_the_cascade_for_good_late_answers_are_kept_for_the_next_call_not_replayed(session):
    inner = Gate()
    agent = agent_with(session, FakeAudio([ASK], SAY), inner)
    agent._caller = CALLER
    await run(agent)
    agent._failures = audio_agent.MAX_FAILURES
    seen = len(inner.seen)
    inner.release.set()
    await settle(agent)
    assert session.replies == 0 and len(inner.seen) == seen  # no cascade reply re-answering the last question
    assert [i.answer for i in agent._missed.take(CALLER, ttl_s=60)] == ["Chronos merged three MRs today."]


@pytest.mark.asyncio
async def test_a_delivery_turn_on_the_cascade_says_nothing(session):
    agent = agent_with(session, FakeAudio(), Inner())
    agent._failures = audio_agent.MAX_FAILURES
    handle = Handle()
    agent._delivery_handle = handle
    from livekit.agents.voice.agent_activity import _SpeechHandleContextVar

    token = _SpeechHandleContextVar.set(handle)
    try:
        assert await run(agent) == []
    finally:
        _SpeechHandleContextVar.reset(token)


@pytest.mark.asyncio
async def test_an_interrupted_delivery_is_tried_again(session):
    inner = Gate()
    audio = FakeAudio([ASK], SAY, TOLD, TOLD)
    agent = agent_with(session, audio, inner)
    session.interrupt = 1
    await run(agent)
    inner.release.set()
    await settle(agent)
    assert session.replies == 2  # the first delivery was cut off: the answer was told again, to the end
    assert agent._late == []


@pytest.mark.asyncio
async def test_a_delivery_cut_off_during_playout_is_tried_again(session):
    inner = Gate()
    agent = agent_with(session, FakeAudio([ASK], SAY, TOLD, TOLD), inner)
    session.cut_playout = 1
    await run(agent)
    inner.release.set()
    await settle(agent)
    assert session.replies == 2 and agent._late == []  # generated in full is not heard in full


@pytest.mark.asyncio
async def test_a_delivery_interrupted_three_times_is_kept_for_the_next_call(session):
    inner = Gate()
    audio = FakeAudio([ASK], SAY, TOLD, TOLD, TOLD)
    agent = agent_with(session, audio, inner)
    agent._caller = CALLER
    session.interrupt = 3
    undelivered = states("undelivered")
    await run(agent)
    inner.release.set()
    await settle(agent)
    assert session.replies == 3 and agent._late == []
    assert states("undelivered") == undelivered + 1
    (kept,) = agent._missed.take(CALLER, ttl_s=60)
    assert kept.missed and kept.answer == "Chronos merged three MRs today."


@pytest.mark.asyncio
async def test_a_delivery_turn_that_fails_before_audio_is_quiet_and_tried_again(session):
    inner = Gate()
    audio = FakeAudio([ASK], SAY, failing(), TOLD)
    agent = agent_with(session, audio, inner)
    await run(agent)
    inner.release.set()
    await settle(agent)
    assert session.replies == 2 and agent._late == []
    assert session.turns[0] == [] and len(inner.seen) == 1  # no text-brain replay of the last reply


@pytest.mark.asyncio
async def test_the_delivery_waits_for_the_caller_to_stop_talking(session):
    session.user_state = "speaking"
    inner = Gate()
    agent = agent_with(session, FakeAudio([ASK], SAY, TOLD), inner)
    await run(agent)
    inner.release.set()
    await asyncio.sleep(0.4)
    assert session.replies == 0
    session.user_state = "listening"
    await settle(agent)
    assert session.replies == 1


@pytest.mark.asyncio
async def test_a_background_ask_past_its_deadline_is_cancelled_and_told_as_failed(session):
    inner = Gate()
    audio = FakeAudio([ASK], SAY, TOLD)
    agent = agent_with(session, audio, inner, AGENT_AUDIO_ASK_BACKGROUND_S=0.3)
    expired = count("expired")
    await run(agent)
    await asyncio.wait_for(inner.cancelled.wait(), 2)
    await settle(agent)
    assert audio.requests[2][0][-1]["content"] == LATE_FAILURE.format(why="it took too long")
    assert count("expired") == expired + 1 and session.replies == 1


@pytest.mark.asyncio
async def test_a_background_ask_that_errors_is_told_as_failed(session):
    class Fails(Gate):
        async def reply(self, history, *, call_id, turn_id, language):
            await self.release.wait()
            raise RuntimeError("peer down")
            yield ""

    inner = Fails()
    audio = FakeAudio([ASK], SAY, TOLD)
    agent = agent_with(session, audio, inner)
    await run(agent)
    inner.release.set()
    await settle(agent)
    assert audio.requests[2][0][-1]["content"] == LATE_FAILURE.format(why="the assistant hit an error")


@pytest.mark.asyncio
async def test_each_late_answer_logs_its_states(session, caplog):
    inner = Gate()
    agent = agent_with(session, FakeAudio([ASK], SAY, TOLD), inner)
    caplog.set_level(logging.INFO, logger="voice_agent")
    await run(agent)
    inner.release.set()
    await settle(agent)
    got = [r.getMessage() for r in caplog.records if r.getMessage().startswith("late_answer")]
    assert got == [
        "late_answer call_id=c ask=1 state=returned tries=0",
        "late_answer call_id=c ask=1 state=played tries=0",
    ]


# ---- missed answers: the next call -------------------------------------------------------


@pytest.mark.asyncio
async def test_an_answer_returned_but_unsaid_at_hangup_is_told_on_the_callers_next_call(session):
    store = MissedAnswers()
    inner = Gate()
    agent = agent_with(session, FakeAudio([ASK], SAY), inner)
    agent._missed, agent._caller = store, CALLER
    session.user_state = "speaking"  # the delivery never gets its turn
    await run(agent)
    inner.release.set()
    await asyncio.sleep(0.05)
    await agent.aclose()
    session.user_state = "listening"
    # the next call from the same number
    audio = FakeAudio([Transcript("From your last call: three MRs."), Pcm(b"\x00\x00")])
    nxt = agent_with(session, audio, Inner(), AGENT_AUDIO_MISSED_CALLERS=f"other/1, {CALLER}")
    nxt._missed = store
    restored = states("restored")
    nxt.start_missed(CALLER)
    await settle(nxt)
    assert session.turns[-1] == ["From your last call: three MRs."]
    result = audio.requests[0][0][-1]["content"]
    assert result.startswith("In the caller's previous call") and "Chronos merged three MRs today." in result
    assert states("restored") == restored + 1 and store.take(CALLER, ttl_s=60) == []


@pytest.mark.asyncio
async def test_a_request_still_running_at_hangup_is_cancelled_and_named_on_the_next_call(session):
    inner = Gate()
    agent = agent_with(session, FakeAudio([ASK], SAY), inner)
    agent._caller = CALLER
    cancelled = count("cancelled")
    await run(agent)
    await agent.aclose()
    assert inner.cancelled.is_set() and count("cancelled") == cancelled + 1 and session.replies == 0
    (kept,) = agent._missed.take(CALLER, ttl_s=60)
    assert kept.answer is None and "still running when the call ended" in kept.result


@pytest.mark.asyncio
async def test_a_request_that_finished_just_before_hangup_keeps_its_answer(session):
    agent = agent_with(session, FakeAudio(), Inner())
    agent._caller = CALLER
    done = asyncio.get_running_loop().create_future()
    done.set_result("Three MRs.")
    ask = audio_agent._Ask("Chronos's MRs?", "c", 1)
    ask.task, ask.watcher = done, asyncio.ensure_future(asyncio.Event().wait())  # its watcher has not run yet
    agent._asks.append(ask)
    await agent.aclose()
    (kept,) = agent._missed.take(CALLER, ttl_s=60)
    assert kept.answer == "Three MRs." and kept.why is None


@pytest.mark.asyncio
async def test_missed_answers_are_per_caller_and_expire(session):
    now = [0.0]
    store = MissedAnswers(clock=lambda: now[0])
    store.keep("+1", LateAnswer("q1", ask_no=1, answer="a1", missed=True))
    store.keep("", LateAnswer("q2", ask_no=2, answer="a2", missed=True))  # no number: nothing kept
    assert list(store._by_caller) == ["+1"]
    assert store.take("+2", ttl_s=60) == []
    now[0] = 120.0
    assert store.take("+1", ttl_s=60) == []  # too old to be news


def test_the_caller_key_is_the_servers_trunk_and_the_number():
    def room(**attributes):
        return SimpleNamespace(
            remote_participants={"a": SimpleNamespace(attributes={}), "b": SimpleNamespace(attributes=attributes)}
        )

    assert caller_key(room(**{"sip.trunkID": "ST_trunk", "sip.phoneNumber": "+15550100"})) == CALLER
    assert caller_key(room(**{"sip.phoneNumber": "+15550100"})) == ""  # a number without the trunk is a claim
    assert caller_key(SimpleNamespace(remote_participants={})) == ""
    assert display_caller("ST_trunk/101") == "ST_trunk/101"  # an internal extension, shown in full
    assert display_caller(CALLER) == "ST_trunk/…00" and display_caller("") == "-"


@pytest.mark.asyncio
async def test_an_unlisted_caller_has_nothing_told_and_nothing_kept(session, caplog):
    store = MissedAnswers()
    store.keep(CALLER, LateAnswer("q", ask_no=1, answer="a", missed=True))
    inner = Gate()
    agent = agent_with(session, FakeAudio([ASK], SAY), inner)  # AGENT_AUDIO_MISSED_CALLERS empty
    agent._missed = store
    caplog.set_level(logging.INFO, logger="voice_agent")
    agent.start_missed(CALLER)
    await run(agent)
    await agent.aclose()  # the background ask is cancelled: nothing kept for an unlisted caller
    assert session.replies == 0 and agent._caller == ""
    assert [item.question for item in store.take(CALLER, ttl_s=60)] == ["q"]  # untouched, not told
    assert "missed_answers call_id=c caller=ST_trunk/…00 allowed=False" in caplog.text


@pytest.mark.asyncio
async def test_no_missed_answers_are_told_when_the_ttl_is_zero(session):
    store = MissedAnswers()
    store.keep("+1", LateAnswer("q", ask_no=1, answer="a", missed=True))
    agent = agent_with(session, FakeAudio(), Inner(), AGENT_AUDIO_MISSED_TTL_S=0)
    agent._missed = store
    agent.start_missed("+1")
    await settle(agent)
    assert session.replies == 0


def test_missed_answers_start_only_on_a_call_in():
    from voice_agent.worker import start_missed_answers

    seen = []
    agent = SimpleNamespace(start_missed=seen.append)
    room = SimpleNamespace(
        remote_participants={
            "b": SimpleNamespace(attributes={"sip.trunkID": "ST_trunk", "sip.phoneNumber": "+15550100"})
        }
    )
    assert not start_missed_answers(agent, room, {"call_id": "x", "reason": "r", "requested_by": ""})
    assert seen == []  # an outbound call: whoever answers is not known to be the caller
    assert start_missed_answers(agent, room, None) and seen == [CALLER]
    assert not start_missed_answers(SimpleNamespace(), room, None)  # the cascade agent has none


# ---- the call ends, and the paths that did not change -------------------------------------


@pytest.mark.asyncio
async def test_an_ask_that_times_out_after_hangup_leaves_no_request_behind(session):
    inner = Gate()
    agent = agent_with(session, FakeAudio([ASK]), inner)
    await agent.aclose()
    assert (await run(agent))[-1] == "Sorry!"
    assert inner.cancelled.is_set() and agent._asks == []


@pytest.mark.asyncio
async def test_build_audio_agent_closes_the_background_with_the_call():
    s = Settings(AGENT_BRAIN="audio", AGENT_ACK_AFTER_S=0, **SLOW)
    inner = Gate()
    agent, close = audio_agent.build_audio_agent(s, brain=inner, call_id="c")
    agent._audio = FakeAudio([ASK], SAY)
    await run(agent)
    await close()
    assert inner.cancelled.is_set()


@pytest.mark.asyncio
async def test_with_no_background_the_timeout_is_still_the_apology(session):
    inner = Gate()
    agent = agent_with(session, FakeAudio([ASK]), inner, AGENT_AUDIO_ASK_BACKGROUND_S=0)
    assert (await run(agent))[-1] == "Sorry!"
    assert inner.cancelled.is_set() and agent._asks == []


@pytest.mark.asyncio
async def test_an_interrupted_ask_before_the_timeout_is_still_cancelled(session):
    inner = Gate()
    agent = agent_with(session, FakeAudio([ASK]), inner, AGENT_AUDIO_ASK_TIMEOUT_S=5)
    gen = agent.llm_node(chat_ctx(("user", "hi")), None, None)
    task = asyncio.ensure_future(gen.__anext__())
    await asyncio.sleep(0.05)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    await gen.aclose()
    assert inner.cancelled.is_set() and agent._asks == []


@pytest.mark.asyncio
async def test_interrupting_the_turn_after_the_timeout_leaves_the_background_request_running(session):
    inner = Gate()
    agent = agent_with(session, FakeAudio([ASK], [Transcript("Still on it."), 5.0], TOLD), inner)
    gen = agent.llm_node(chat_ctx(("user", "hi")), None, None)
    while not agent._asks or agent._asks[0].watcher is None:  # until the ask is handed to the background
        await asyncio.wait_for(gen.__anext__(), 2)
    task = asyncio.ensure_future(gen.__anext__())
    await asyncio.sleep(0.05)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    await gen.aclose()
    assert agent._asks and not inner.cancelled.is_set()
    inner.release.set()
    await settle(agent)
    assert agent._asks == [] and session.replies == 1


@pytest.mark.asyncio
async def test_a_session_closing_during_the_delivery_wait_raises_nothing(session, monkeypatch):
    def closing():
        raise RuntimeError("AgentSession is closing")

    monkeypatch.setattr(session, "generate_reply", closing)
    inner = Gate()
    agent = agent_with(session, FakeAudio([ASK], SAY), inner)
    await run(agent)
    inner.release.set()
    await settle(agent)
    assert agent._delivery.done() and agent._delivery.exception() is None


# ---- settings ----------------------------------------------------------------------------


def test_the_new_settings_and_their_compose_passthrough():
    from tests.unit.voice_agent.test_deploy_compose import _agent_environment

    s, env = Settings(), _agent_environment()
    assert s.AGENT_AUDIO_ASK_BACKGROUND_S == 240.0 and s.AGENT_AUDIO_MISSED_TTL_S == 86400.0
    assert s.AGENT_AUDIO_SELF_MODEL == ""
    assert env["AGENT_AUDIO_ASK_BACKGROUND_S"] == "${AGENT_AUDIO_ASK_BACKGROUND_S:-240}"
    assert env["AGENT_AUDIO_MISSED_TTL_S"] == "${AGENT_AUDIO_MISSED_TTL_S:-86400}"
    assert env["AGENT_AUDIO_SELF_MODEL"] == "${AGENT_AUDIO_SELF_MODEL:-}"


@pytest.mark.asyncio
async def test_the_self_model_follows_the_persona_in_every_request(session):
    audio = FakeAudio([Transcript("Hi"), Pcm(b"\x00\x00")])
    agent = agent_with(
        session, audio, Inner(), AGENT_AUDIO_SELF_MODEL="You are the voice. Iris main is the full agent."
    )
    await run(agent)
    system = audio.requests[0][0][0]["content"]
    assert system.startswith("You are Test.") and system.endswith("You are the voice. Iris main is the full agent.")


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
    assert timeout_s == 245.0
