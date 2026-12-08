"""The session in use: /token assertions, the brain requests, the spoken reset, reported usage."""

from __future__ import annotations

from types import SimpleNamespace

import jwt as pyjwt
import pytest
from fastapi.testclient import TestClient
from livekit import rtc
from livekit.agents import StopResponse

from core.settings import Settings
from tests.unit.voice_agent.audio_fakes import FakeAudio, chat_ctx
from tests.unit.voice_agent.test_audio_agent import ASK, Inner, make, run
from tests.unit.voice_agent.test_audio_background import TOLD
from voice_agent import metrics, web, worker
from voice_agent import sessions as call_sessions
from voice_agent.sessions import CallerSessions, CallSession, call_session

TOKEN = "t" * 40
SECRET = "x" * 40


# ---- /token ------------------------------------------------------------------------------


def token_client(monkeypatch, *, caller_token=TOKEN):
    s = Settings(LIVEKIT_API_KEY="testkey", LIVEKIT_API_SECRET=SECRET, AGENT_CALLER_TOKEN=caller_token)
    monkeypatch.setattr(web, "get_settings", lambda: s)
    return TestClient(web.app)


def claims(response):
    return pyjwt.decode(response.json()["token"], SECRET, algorithms=["HS256"])


def assertions(result):
    return metrics.CALLER_ASSERTIONS.labels(result=result)._value.get()


def test_a_bridge_with_the_token_can_name_its_caller(monkeypatch):
    client = token_client(monkeypatch)
    before = assertions("accepted")
    r = client.get("/token", headers={"Authorization": f"Bearer {TOKEN}", "X-Voice-Caller": "alice"})
    assert r.status_code == 200
    assert claims(r)["attributes"] == {"voice.caller": "alice"}
    assert not claims(r)["video"].get("canUpdateOwnMetadata", False)
    assert assertions("accepted") == before + 1


def test_a_plain_token_names_nobody_and_cannot_change_that(monkeypatch):
    r = token_client(monkeypatch).get("/token")
    assert "voice.caller" not in claims(r).get("attributes", {})
    assert claims(r)["video"]["canUpdateOwnMetadata"] is False


@pytest.mark.parametrize(
    "headers",
    [
        {"X-Voice-Caller": "alice"},
        {"X-Voice-Caller": "alice", "Authorization": "Bearer wrong"},
        {"X-Voice-Caller": "a b", "Authorization": f"Bearer {TOKEN}"},
        {"X-Voice-Caller": "", "Authorization": f"Bearer {TOKEN}"},
    ],
)
def test_a_caller_claim_that_cannot_be_trusted_gets_no_token(monkeypatch, headers):
    before = assertions("rejected")
    r = token_client(monkeypatch).get("/token", headers=headers)
    assert r.status_code == 401 and "token" not in r.json()
    assert assertions("rejected") == before + 1


def test_with_no_caller_token_configured_nobody_can_be_named(monkeypatch):
    client = token_client(monkeypatch, caller_token="")
    for bearer in ("Bearer ", "Bearer", f"Bearer {TOKEN}"):
        assert client.get("/token", headers={"X-Voice-Caller": "alice", "Authorization": bearer}).status_code == 401


# ---- the brain requests -------------------------------------------------------------------


def sessions():
    return CallerSessions(secret="k", ttl_s=3600, max_requests=3)


def agent_for(store, caller, *, call_id="call-1", audio=None, inner=None, **kw):
    agent = make(audio or FakeAudio([ASK], TOLD), inner or Inner(), **kw)
    agent.sessions = CallSession(call_id, store, lambda: caller)
    return agent


@pytest.mark.asyncio
async def test_an_ask_uses_the_callers_session_on_every_call():
    store = sessions()
    first, second, other = Inner(), Inner(), Inner()
    await run(agent_for(store, "assert/alice", inner=first))
    await run(agent_for(store, "assert/alice", call_id="call-2", inner=second))
    await run(agent_for(store, "assert/bob", call_id="call-3", inner=other))
    assert first.seen[0][1] == second.seen[0][1] != other.seen[0][1]
    assert first.seen[0][1].startswith("caller-")


@pytest.mark.asyncio
async def test_the_cascade_uses_the_callers_session_too():
    store = sessions()
    inner = Inner()
    settings = Settings(AGENT_ACK_AFTER_S=0, AGENT_FILLER_AFTER_S=0)
    agent = worker.VoiceAgent(brain=inner, settings=settings, call_id="call-1")
    agent.sessions = CallSession("call-1", store, lambda: "assert/alice")
    assert [c async for c in agent.llm_node(chat_ctx(("user", "hi")), None, None)]
    assert inner.seen[0][1] == store.open("assert/alice")[0]


def test_an_agent_without_a_verified_caller_keys_on_the_call():
    assert make(FakeAudio()).sessions.key() == "c"


# ---- the spoken reset ----------------------------------------------------------------------


class Spoken:
    def __init__(self, agent, monkeypatch):
        self.said: list[str] = []
        self.history_cleared = 0

        async def say(text):
            self.said.append(text)

        async def clear(ctx, **_):
            self.history_cleared += len(ctx.items) == 0

        monkeypatch.setattr(agent, "say_line", say)
        monkeypatch.setattr(agent, "update_chat_ctx", clear)


def message(text):
    return SimpleNamespace(text_content=text)


@pytest.mark.asyncio
async def test_clear_session_drops_the_session_and_the_history_and_says_so(monkeypatch):
    store = sessions()
    agent = agent_for(store, "assert/alice")
    spoken = Spoken(agent, monkeypatch)
    before = agent.sessions.key()
    with pytest.raises(StopResponse):
        await agent.on_user_turn_completed(None, message("Clear session."))
    assert agent.sessions.key() != before
    assert spoken.history_cleared == 1
    assert spoken.said == [agent._settings.AGENT_MSG_SESSION_RESET]


@pytest.mark.asyncio
async def test_an_ordinary_sentence_resets_nothing(monkeypatch):
    agent = agent_for(sessions(), "assert/alice")
    spoken = Spoken(agent, monkeypatch)
    before = agent.sessions.key()
    await agent.on_user_turn_completed(None, message("what did we say in the last session?"))
    assert agent.sessions.key() == before and spoken.said == []


@pytest.mark.asyncio
async def test_a_session_over_the_cap_is_announced_before_the_next_answer(monkeypatch):
    store = sessions()
    agent = agent_for(store, "assert/alice")
    spoken = Spoken(agent, monkeypatch)
    old = agent.sessions.request()
    for _ in range(2):
        agent.sessions.turn()
        agent.sessions.request()
    await agent.on_user_turn_completed(None, message("and the backups?"))
    assert agent.sessions.key() != old
    assert spoken.said == [agent._settings.AGENT_MSG_SESSION_FRESH]


# ---- counting -------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_each_ask_counts_against_the_session():
    store = CallerSessions(secret="k", ttl_s=3600, max_requests=1)
    first, second = Inner(), Inner()
    await run(agent_for(store, "assert/alice", inner=first))
    await run(agent_for(store, "assert/alice", call_id="call-2", inner=second))
    assert first.seen[0][1] != second.seen[0][1]


# ---- missed answers ------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_asserted_caller_keeps_missed_answers_without_being_listed():
    agent = make(FakeAudio(), AGENT_AUDIO_MISSED_CALLERS="")
    agent.start_missed("assert/alice")
    assert agent._caller == "assert/alice"


def test_missed_answers_get_the_asserted_caller():
    seen = []
    agent = SimpleNamespace(start_missed=seen.append)
    participant = SimpleNamespace(
        attributes={"voice.caller": "alice"}, kind=rtc.ParticipantKind.PARTICIPANT_KIND_STANDARD
    )
    room = SimpleNamespace(remote_participants={"p": participant})
    assert worker.start_missed_answers(agent, room, None)
    assert seen == ["assert/alice"]


# ---- the call's session, as the entrypoint builds it ------------------------------------------


def asserted_room():
    participant = SimpleNamespace(
        attributes={"voice.caller": "alice"}, kind=rtc.ParticipantKind.PARTICIPANT_KIND_STANDARD
    )
    return SimpleNamespace(remote_participants={"p": participant})


def brain_settings(**kw):
    base = {"LIVEKIT_API_SECRET": SECRET, "AGENT_LLM_SESSION_HEADER": "X-Session"}
    base.update(kw)
    return Settings(**base)


@pytest.fixture()
def fresh_store(monkeypatch):
    monkeypatch.setattr(call_sessions, "_shared", None)


def test_a_call_in_from_a_verified_caller_gets_their_session(fresh_store):
    s = brain_settings()
    assert call_session(s, s, "call-1", asserted_room(), outbound=False).key().startswith("caller-")


def test_an_outbound_call_never_does(fresh_store):
    s = brain_settings()
    assert call_session(s, s, "call-1", asserted_room(), outbound=True).key() == "call-1"


@pytest.mark.parametrize("off", [{"AGENT_LLM_SESSION_HEADER": ""}, {"AGENT_SESSION_TTL_S": 0}, {"AGENT_BRAIN": "nats"}])
def test_sessions_stay_per_call_when_switched_off_or_unsupported(fresh_store, off):
    s = brain_settings(**off)
    assert call_session(s, s, "call-1", asserted_room(), outbound=False).key() == "call-1"


def test_a_token_pasted_with_a_newline_still_matches(monkeypatch):
    client = token_client(monkeypatch, caller_token=f"{TOKEN}\n")
    r = client.get("/token", headers={"Authorization": f"Bearer {TOKEN}", "X-Voice-Caller": "alice"})
    assert r.status_code == 200


@pytest.mark.asyncio
async def test_a_line_that_cannot_be_said_does_not_cost_the_turn(monkeypatch):
    store = CallerSessions(secret="k", ttl_s=3600, max_requests=1)
    agent = agent_for(store, "assert/alice")

    async def broken(text):
        raise RuntimeError("no session")

    monkeypatch.setattr(agent, "say_line", broken)
    agent.sessions.request()
    await agent.on_user_turn_completed(None, message("and the backups?"))  # no exception: the reply goes on
