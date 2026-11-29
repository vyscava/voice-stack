"""The talking-model client, the persona cache and the settings around AGENT_BRAIN=audio."""

from __future__ import annotations

import json

import httpx
import pytest
from pydantic import SecretStr

from core.settings import Settings
from tests.unit.voice_agent.audio_fakes import KEY, Pieces, audio_turn, b64, delta, sse
from voice_agent import audio_brain, worker
from voice_agent.audio_brain import AudioError, Pcm, ToolCall, Transcript
from voice_agent.audio_persona import PERSONA_REQUEST, RULES, PersonaCache
from voice_agent.brains import Turn


async def collect(turn, messages=None, tools=None):
    return [e async for e in turn.stream(messages or [{"role": "user", "content": "hi"}], tools)]


@pytest.mark.asyncio
async def test_transcript_and_audio_are_parsed_with_base64_split_off_the_4_char_boundary():
    pcm = bytes(range(60))
    text = b64(pcm)
    cuts = [text[:5], text[5:6], text[6:31], text[31:]]  # none of them 4-aligned
    chunks = [delta(audio={"data": c, "transcript": t}) for c, t in zip(cuts, ["Hel", "lo", "", " there"], strict=True)]
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        seen["auth"] = request.headers["authorization"]
        return httpx.Response(200, stream=Pieces(*(sse(c, done=False) for c in chunks), b"data: [DONE]\n\n"))

    events = await collect(audio_turn(handler))
    assert b"".join(e.data for e in events if isinstance(e, Pcm)) == pcm
    assert "".join(e.text for e in events if isinstance(e, Transcript)) == "Hello there"
    body = seen["body"]
    assert body["modalities"] == ["text", "audio"] and body["audio"] == {"voice": "alloy", "format": "pcm16"}
    assert body["stream"] is True and "tools" not in body
    assert seen["auth"] == f"Bearer {KEY}"


@pytest.mark.asyncio
async def test_a_tool_call_is_yielded_whole_after_its_deltas_across_chunks():
    first = delta(tool_calls=[{"index": 0, "id": "call_1", "type": "function", "function": {"name": "ask_assistant"}}])
    second = delta(tool_calls=[{"index": 0, "function": {"arguments": '{"question": "is the'}}])
    third = delta(tool_calls=[{"index": 0, "function": {"arguments": ' NAS up?"}'}}])
    events = await collect(
        audio_turn(lambda r: httpx.Response(200, content=sse(first, second, third))), tools=[audio_brain.ASK_TOOL]
    )
    assert events == [ToolCall(id="call_1", name="ask_assistant", arguments='{"question": "is the NAS up?"}')]


@pytest.mark.asyncio
async def test_an_http_error_raises_without_the_key_even_when_the_server_echoes_it():
    turn = audio_turn(lambda r: httpx.Response(401, text=f"bad key {KEY}"))
    with pytest.raises(AudioError) as exc:
        await collect(turn)
    assert "401" in str(exc.value) and KEY not in str(exc.value) and KEY not in repr(exc.value)


@pytest.mark.asyncio
async def test_an_in_stream_error_raises_without_the_key():
    body = sse(delta(audio={"transcript": "x"}), {"error": {"message": f"upstream failed for {KEY}"}})
    with pytest.raises(AudioError) as exc:
        await collect(audio_turn(lambda r: httpx.Response(200, content=body)))
    assert "upstream failed" in str(exc.value) and KEY not in str(exc.value)


@pytest.mark.asyncio
async def test_a_transport_error_is_an_audio_error_without_the_key():
    def handler(request):
        raise httpx.ConnectError(f"cannot connect with {KEY}")

    with pytest.raises(AudioError) as exc:
        await collect(audio_turn(handler))
    assert "ConnectError" in str(exc.value) and KEY not in str(exc.value)


@pytest.mark.asyncio
async def test_closing_the_event_stream_closes_the_http_response():
    body = Pieces(sse(delta(audio={"data": b64(b"abc" * 4), "transcript": "Hi"}), done=False), hang=True)
    turn = audio_turn(lambda r: httpx.Response(200, stream=body))
    events = turn.stream([{"role": "user", "content": "hi"}])
    assert [type(await events.__anext__()) for _ in range(2)] == [Transcript, Pcm]
    await events.aclose()  # what a barge-in does through llm_node
    assert body.closed


# ---- persona -------------------------------------------------------------------------


class Writer:
    def __init__(self, *pieces, fail=False):
        self.pieces, self.fail, self.seen = pieces, fail, []

    async def reply(self, history, *, call_id, turn_id, language):
        self.seen.append(history)
        if self.fail:
            raise RuntimeError("down")
        for p in self.pieces:
            yield p


@pytest.mark.asyncio
async def test_the_persona_from_the_inner_brain_replaces_the_default_once_ready():
    cache = PersonaCache(default="You are a default assistant.", ttl_s=60)
    assert cache.prompt().startswith("You are a default assistant.") and RULES in cache.prompt()
    brain = Writer("You are Ada, ", "dry and kind.")
    assert await cache.refresh(brain, timeout_s=1) is True
    assert brain.seen == [[Turn("user", PERSONA_REQUEST)]]
    assert cache.prompt().startswith("You are Ada, dry and kind.")
    assert "default assistant" not in cache.prompt() and "ask_assistant" in cache.prompt()


@pytest.mark.asyncio
async def test_a_failed_or_empty_refresh_keeps_the_default_and_then_the_last_good_persona():
    cache = PersonaCache(default="Default.", ttl_s=60)
    assert await cache.refresh(Writer(fail=True), timeout_s=1) is False
    assert await cache.refresh(Writer("  "), timeout_s=1) is False
    assert cache.prompt().startswith("Default.")
    assert await cache.refresh(Writer("Persona A."), timeout_s=1)
    assert await cache.refresh(Writer(fail=True), timeout_s=1) is False
    assert cache.prompt().startswith("Persona A.")


# ---- settings ------------------------------------------------------------------------


def _settings(**kw) -> Settings:
    return Settings(LIVEKIT_URL="ws://lk:7880", LIVEKIT_API_KEY="k", LIVEKIT_API_SECRET="s", **kw)


def test_audio_brain_without_a_key_fails_at_worker_start():
    with pytest.raises(ValueError, match="AGENT_OPENROUTER_API_KEY"):
        worker.worker_options(_settings(AGENT_BRAIN="audio"))
    with pytest.raises(ValueError, match="AGENT_OPENROUTER_API_KEY"):
        worker.worker_options(_settings(AGENT_BRAIN="audio", AGENT_OPENROUTER_API_KEY=SecretStr("  ")))


def test_audio_brain_with_a_key_starts_and_the_inner_brain_must_be_real():
    ok = _settings(AGENT_BRAIN="audio", AGENT_OPENROUTER_API_KEY=SecretStr(KEY))
    assert worker.worker_options(ok).ws_url == "ws://lk:7880"
    with pytest.raises(ValueError, match="AGENT_BRAIN_INNER"):
        worker.worker_options(ok.model_copy(update={"AGENT_BRAIN_INNER": "audio"}))


def test_other_brains_never_need_the_key():
    assert worker.worker_options(_settings(AGENT_BRAIN="openai")).ws_url == "ws://lk:7880"


def test_the_inner_brain_is_built_from_agent_brain_inner():
    s = _settings(AGENT_BRAIN="audio", AGENT_BRAIN_INNER="NATS")
    assert audio_brain.inner_settings(s).AGENT_BRAIN == "nats" and s.AGENT_BRAIN == "audio"


def test_audio_defaults_keep_the_cascade_and_name_the_measured_model():
    s = _settings()
    assert s.AGENT_BRAIN == "openai" and s.AGENT_BRAIN_INNER == "openai"
    assert (s.AGENT_AUDIO_MODEL, s.AGENT_AUDIO_VOICE) == ("openai/gpt-audio-mini", "alloy")
    assert s.AGENT_AUDIO_TIMEOUT_S == 5.0 and s.AGENT_AUDIO_PERSONA_TTL_S == 21600.0
    assert worker.turn_handling(_settings(AGENT_BRAIN="audio", AGENT_PREEMPTIVE_GENERATION=True))[
        "preemptive_generation"
    ] == {"enabled": False}


@pytest.mark.asyncio
async def test_the_refresher_retries_after_a_failure_and_then_waits_the_ttl():
    import asyncio

    class Flaky(Writer):
        calls = 0

        async def reply(self, history, *, call_id, turn_id, language):
            Flaky.calls += 1
            if Flaky.calls == 1:
                raise RuntimeError("not yet")
            yield "Persona B."

    cache = PersonaCache(default="Default.", ttl_s=30)
    task = asyncio.ensure_future(cache.run(Flaky(), timeout_s=1, retry_s=0.01))
    for _ in range(100):
        await asyncio.sleep(0.01)
        if cache.prompt().startswith("Persona B."):
            break
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    assert cache.prompt().startswith("Persona B.") and Flaky.calls == 2


@pytest.mark.parametrize(
    ("url", "ok"),
    [
        ("https://openrouter.ai/api/v1", True),
        ("http://localhost:8080/v1", True),
        ("http://127.0.0.1:9/v1", True),
        ("http://openrouter.example/api/v1", False),
        ("ftp://openrouter.ai", False),
        ("openrouter.ai/api/v1", False),
    ],
)
def test_the_base_url_must_be_https_unless_loopback(url, ok):
    s = _settings(AGENT_BRAIN="audio", AGENT_OPENROUTER_API_KEY=SecretStr(KEY), AGENT_OPENROUTER_BASE_URL=url)
    if ok:
        worker.worker_options(s)
    else:
        with pytest.raises(ValueError, match="AGENT_OPENROUTER_BASE_URL"):
            worker.worker_options(s)
