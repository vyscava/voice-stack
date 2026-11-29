"""The ask timeout and repeated progress lines, hosted STT with key terms, and the input gain."""

from __future__ import annotations

import asyncio
import logging

import httpx
import numpy as np
import pytest
from livekit import rtc
from livekit.agents import APIStatusError, stt
from livekit.agents.types import APIConnectOptions
from pydantic import SecretStr, ValidationError

from core.settings import Settings
from tests.unit.voice_agent.audio_fakes import FakeAudio
from tests.unit.voice_agent.test_audio_agent import ASK, Inner, make, queued, run
from tests.unit.voice_agent.test_denoise import SAMPLE_RATE, Source, drain, frame
from voice_agent import metrics, worker
from voice_agent.audio_brain import Pcm
from voice_agent.denoise import DenoisedAudioInput
from voice_agent.fallback_stt import FallbackBatchSTT
from voice_agent.hosted_stt import HostedSTT, parse_keyterms

KEY = "sk-or-secret-key-456"

# ---- ask timeout and repeated progress ---------------------------------------------------


def texts(agent):
    return [v for k, v in queued(agent) if k == "tts" and isinstance(v, str)]


@pytest.mark.asyncio
async def test_the_ask_waits_for_the_ask_timeout_not_the_brain_timeout():
    agent = make(
        FakeAudio([ASK], [Pcm(b"\x00\x00")]),
        Inner("The crew finished.", delay=0.25),
        AGENT_BRAIN_TIMEOUT_S=0.05,  # normal-turn silence: would cut this ask off
        AGENT_AUDIO_ASK_TIMEOUT_S=2.0,
        AGENT_ACK_AFTER_S=0,
        AGENT_FILLER_AFTER_S=0,
    )
    out = await run(agent)
    assert "Sorry!" not in out and agent._channels[-1].queue.get_nowait()[0] == "pcm"  # the answer, then its audio


@pytest.mark.asyncio
async def test_an_inner_brain_slower_than_the_ask_timeout_gets_the_apology():
    agent = make(
        FakeAudio([ASK]),
        Inner(delay=5),
        AGENT_BRAIN_TIMEOUT_S=60,
        AGENT_AUDIO_ASK_TIMEOUT_S=0.1,
        AGENT_AUDIO_ASK_BACKGROUND_S=0,  # no background: the timeout is the apology
        AGENT_ACK_AFTER_S=0,
    )
    assert await run(agent) == ["Sorry!"]


def test_the_ask_timeout_and_progress_defaults():
    s = Settings()
    assert s.AGENT_AUDIO_ASK_TIMEOUT_S == 45.0 and s.AGENT_AUDIO_PROGRESS_EVERY_S == 8.0


def fast(agent, every):
    """Progress repeats at test speed: the setting itself refuses anything under two seconds."""
    agent._settings = agent._settings.model_copy(update={"AGENT_AUDIO_PROGRESS_EVERY_S": every})
    return agent


async def run_while_playing(agent):
    """The turn with a consumer taking lines off the channel the way a running tts_node does."""
    lines: list[str] = []
    out: list[str] = []

    async def consume():
        while True:
            for channel in list(agent._channels):
                while not channel.queue.empty():
                    kind, value = channel.queue.get_nowait()
                    if kind == "tts" and isinstance(value, str):
                        lines.append(value)
            await asyncio.sleep(0.005)

    consumer = asyncio.ensure_future(consume())
    try:
        out = await run(agent)
    finally:
        consumer.cancel()
        await asyncio.gather(consumer, return_exceptions=True)
    return {"out": out, "lines": lines}


@pytest.mark.asyncio
async def test_progress_lines_repeat_and_rotate_on_a_slow_inner_brain():
    agent = make(
        FakeAudio([ASK], [Pcm(b"\x00\x00")]),
        Inner(delay=0.5),
        AGENT_ACK_AFTER_S=0.02,
        AGENT_PROGRESS_AFTER_S=0.04,
        AGENT_MSG_PROGRESS="One.|Two.|Three.",
        AGENT_AUDIO_ASK_TIMEOUT_S=5,
    )
    fast(agent, 0.06)
    spoken = await run_while_playing(agent)
    out, lines = spoken["out"], spoken["lines"]
    assert lines[0] == "Hmm, let me think. "
    progress = lines[1:]
    assert len(progress) >= 4  # not once: every 0.06 s for ~0.4 s
    assert progress[:4] == ["One. ", "Two. ", "Three. ", "One. "]  # rotated through the phrases
    assert [t for t in out if t.strip() in ("One.", "Two.", "Three.")] == progress  # and yielded as text


@pytest.mark.asyncio
async def test_with_every_zero_the_progress_line_plays_once():
    agent = make(
        FakeAudio([ASK], [Pcm(b"\x00\x00")]),
        Inner(delay=0.3),
        AGENT_ACK_AFTER_S=0.02,
        AGENT_PROGRESS_AFTER_S=0.04,
        AGENT_AUDIO_PROGRESS_EVERY_S=0,
        AGENT_MSG_PROGRESS="One.|Two.",
    )
    await run(agent)
    assert texts(agent)[1:] == ["One. "]


@pytest.mark.asyncio
async def test_no_line_plays_once_the_answer_has_arrived():
    agent = make(
        FakeAudio([ASK], [Pcm(b"\x00\x00")]),
        Inner(delay=0.1),
        AGENT_ACK_AFTER_S=0.02,
        AGENT_PROGRESS_AFTER_S=0.03,
    )
    fast(agent, 0.05)
    await run(agent)
    channel = agent._channels[-1]
    size = channel.queue.qsize()
    await asyncio.sleep(0.25)  # several repeat intervals after the answer
    assert channel.queue.qsize() == size
    kinds = []
    while not channel.queue.empty():
        kinds.append(channel.queue.get_nowait()[0])
    assert kinds[-2:] == ["pcm", "end"]  # nothing spoken after the answer's audio


# ---- hosted STT --------------------------------------------------------------------------


def buffer():
    return [rtc.AudioFrame(b"\x01\x00" * 480, 24000, 1, 480)]


def hosted(handler, **kw):
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return HostedSTT(
        base_url="https://or.example/api/v1/", api_key=KEY, model="elevenlabs/scribe-v2", client=client, **kw
    )


ONCE = APIConnectOptions(max_retry=0, timeout=5)


def ok(request):
    return httpx.Response(200, json={"text": "hello there"})


def test_parse_keyterms():
    assert parse_keyterms(" Acme, ,Zephyr Labs ,") == ["Acme", "Zephyr Labs"]
    assert parse_keyterms("") == []


@pytest.mark.asyncio
async def test_a_transcript_is_a_final_event_with_the_text_and_no_language():
    event = await hosted(ok).recognize(buffer(), conn_options=ONCE)
    assert event.type == stt.SpeechEventType.FINAL_TRANSCRIPT
    assert event.alternatives[0].text == "hello there" and not event.alternatives[0].language


@pytest.mark.asyncio
async def test_the_model_and_the_wav_are_sent_and_keyterms_only_when_configured():
    seen = {}

    def handler(request):
        seen["body"], seen["url"], seen["auth"] = request.content, str(request.url), request.headers["authorization"]
        return httpx.Response(200, json={"text": "x"})

    await hosted(handler).recognize(buffer(), conn_options=ONCE)
    body = seen["body"]
    assert seen["url"] == "https://or.example/api/v1/audio/transcriptions" and seen["auth"] == f"Bearer {KEY}"
    assert b'name="model"' in body and b"elevenlabs/scribe-v2" in body
    assert b'name="file"; filename="file.wav"' in body and b"RIFF" in body
    assert b"keyterms" not in body  # nova-3 rejects the field outright


@pytest.mark.asyncio
async def test_each_keyterm_is_its_own_repeated_multipart_field():
    seen = {}

    def handler(request):
        seen["body"] = request.content
        return httpx.Response(200, json={"text": "x"})

    await hosted(handler, keyterms=["Acme", "Zephyr Labs"]).recognize(buffer(), conn_options=ONCE)
    body = seen["body"]
    assert body.count(b'name="keyterms"') == 2 and b"Acme" in body and b"Zephyr Labs" in body


@pytest.mark.asyncio
async def test_an_http_error_carries_its_status_and_never_the_key():
    def handler(request):
        return httpx.Response(401, text=f"invalid key {KEY}")

    with pytest.raises(APIStatusError) as exc:
        await hosted(handler).recognize(buffer(), conn_options=ONCE)
    assert exc.value.status_code == 401 and KEY not in str(exc.value) and KEY not in repr(exc.value)


@pytest.mark.asyncio
async def test_a_transport_error_is_a_connection_error_without_the_key():
    from livekit.agents import APIConnectionError

    def handler(request):
        raise httpx.ConnectError(f"cannot connect with {KEY}")

    with pytest.raises(APIConnectionError) as exc:
        await hosted(handler).recognize(buffer(), conn_options=ONCE)
    assert KEY not in str(exc.value) and KEY not in repr(exc.value)


@pytest.mark.asyncio
async def test_a_401_from_the_hosted_primary_is_logged_at_error_without_the_key_and_the_fallback_answers(caplog):
    caplog.set_level(logging.WARNING, logger="voice_agent")

    class Local(stt.STT):
        def __init__(self):
            super().__init__(capabilities=stt.STTCapabilities(streaming=False, interim_results=False))

        async def _recognize_impl(self, buffer, *, language=None, conn_options):
            return stt.SpeechEvent(
                type=stt.SpeechEventType.FINAL_TRANSCRIPT, alternatives=[stt.SpeechData(text="local", language="")]
            )

    primary = hosted(lambda r: httpx.Response(401, text=f"bad {KEY}"))
    chain = FallbackBatchSTT(primary=primary, fallback=Local())
    event = await chain.recognize(buffer(), conn_options=ONCE)
    assert event.alternatives[0].text == "local"
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert errors and KEY not in caplog.text


def test_the_hosted_stt_is_this_class_with_the_configured_keyterms():
    s = Settings(
        AGENT_STT_PROVIDER="openrouter",
        AGENT_OPENROUTER_API_KEY=SecretStr(KEY),
        AGENT_STT_MODEL="elevenlabs/scribe-v2",
        AGENT_STT_KEYTERMS="Acme, Zephyr",
    )
    got = worker.build_stt(s, vad=object())
    assert isinstance(got, FallbackBatchSTT) and isinstance(got.primary, HostedSTT)
    assert got.primary._keyterms == ["Acme", "Zephyr"] and got.primary.model == "elevenlabs/scribe-v2"
    assert not got.primary.capabilities.streaming and not got.primary.capabilities.interim_results
    assert Settings().AGENT_STT_KEYTERMS == ""


def test_the_new_settings_pass_through_compose():
    from tests.unit.voice_agent.test_deploy_compose import _agent_environment

    env = _agent_environment()
    assert env["AGENT_STT_KEYTERMS"] == "${AGENT_STT_KEYTERMS:-}"
    assert env["AGENT_NOISE_FILTER_INPUT_GAIN_DB"] == "${AGENT_NOISE_FILTER_INPUT_GAIN_DB:-0.0}"
    assert env["AGENT_AUDIO_ASK_TIMEOUT_S"] == "${AGENT_AUDIO_ASK_TIMEOUT_S:-45}"
    assert env["AGENT_AUDIO_PROGRESS_EVERY_S"] == "${AGENT_AUDIO_PROGRESS_EVERY_S:-8}"


# ---- input gain --------------------------------------------------------------------------


class Recorder:
    def __init__(self):
        self.hops = []
        self.closed = False

    def process(self, hop):
        self.hops.append(hop.copy())
        return hop

    def close(self):
        self.closed = True


def fed(level, db=None, frames=1):
    rec = Recorder()
    kw = {} if db is None else {"input_gain_db": db}
    samples = np.full(4800, level, dtype=np.float32)
    inp = DenoisedAudioInput(Source([frame(samples) for _ in range(frames)]), lambda: rec, prebuilt=rec, **kw)
    drain(inp, frames)
    return np.concatenate(rec.hops)


def test_the_default_leaves_the_signal_unchanged():
    got = fed(0.4)
    assert np.allclose(got, 0.4, atol=1e-4)


def test_a_negative_gain_turns_the_input_down_before_the_filter():
    assert np.allclose(fed(0.8, db=-6.0), 0.8 * 10 ** (-6 / 20), atol=1e-3)
    assert np.allclose(fed(0.4, db=-24.0), 0.4 * 10 ** (-24 / 20), atol=1e-3)


def test_a_positive_gain_amplifies_and_is_clipped_at_full_scale():
    assert np.allclose(fed(0.1, db=6.0), 0.1 * 10 ** (6 / 20), atol=1e-3)
    assert float(fed(0.5, db=12.0).max()) <= 1.0 and np.allclose(fed(0.5, db=12.0), 1.0, atol=1e-3)
    assert float(fed(-0.5, db=12.0).min()) >= -1.0


def test_the_gain_setting_is_limited_to_minus_24_to_plus_12_db():
    assert Settings().AGENT_NOISE_FILTER_INPUT_GAIN_DB == 0.0
    assert Settings(AGENT_NOISE_FILTER_INPUT_GAIN_DB=-24.0) and Settings(AGENT_NOISE_FILTER_INPUT_GAIN_DB=12.0)
    for bad in (-24.5, 12.5):
        with pytest.raises(ValidationError):
            Settings(AGENT_NOISE_FILTER_INPUT_GAIN_DB=bad)


def peak_count():
    return next(s.value for m in metrics.INPUT_PEAK.collect() for s in m.samples if s.name.endswith("_count"))


def peak_sum():
    return next(s.value for m in metrics.INPUT_PEAK.collect() for s in m.samples if s.name.endswith("_sum"))


def test_the_input_peak_is_recorded_per_frame_before_the_gain_while_the_filter_runs():
    count, total = peak_count(), peak_sum()
    fed(0.5, db=-12.0, frames=2)
    assert peak_count() == count + 2
    assert peak_sum() == pytest.approx(total + 2 * 0.5, abs=0.01)  # the input's peak, not the turned-down one


def test_no_peak_is_recorded_when_the_filter_is_off():
    count = peak_count()

    def broken():
        raise OSError("cannot load")

    samples = np.full(4800, 0.9, dtype=np.float32)
    inp = DenoisedAudioInput(Source([frame(samples)]), broken)
    drain(inp, 1)  # pass-through: the filter never ran
    assert peak_count() == count
    assert SAMPLE_RATE == 48000


@pytest.mark.asyncio
async def test_a_progress_repeat_is_skipped_while_lines_are_still_unspoken():
    agent = make(
        FakeAudio([ASK], [Pcm(b"\x00\x00")]),
        Inner(delay=0.6),
        AGENT_ACK_AFTER_S=0.02,
        AGENT_PROGRESS_AFTER_S=0.04,
        AGENT_MSG_PROGRESS="One.|Two.|Three.",
        AGENT_AUDIO_ASK_TIMEOUT_S=5,
    )
    fast(agent, 0.05)
    channel_items: list[str] = []

    async def late_consumer():
        await asyncio.sleep(0.3)  # nobody plays for 0.3 s: the lines would pile up
        channel = agent._channels[-1]
        channel_items.append(str(channel.queue.qsize()))

    watcher = asyncio.ensure_future(late_consumer())
    await run(agent)
    await watcher
    # think + first progress (2 text lines + 2 flushes) = 4 items; no repeat joined them while unspoken
    assert channel_items == ["4"]


@pytest.mark.asyncio
async def test_progress_repeats_are_capped():
    from voice_agent import audio_agent

    agent = make(
        FakeAudio([ASK], [Pcm(b"\x00\x00")]),
        Inner(delay=0.7),
        AGENT_ACK_AFTER_S=0.01,
        AGENT_PROGRESS_AFTER_S=0.02,
        AGENT_MSG_PROGRESS="P.",
        AGENT_AUDIO_ASK_TIMEOUT_S=5,
    )
    fast(agent, 0.02)
    lines = (await run_while_playing(agent))["lines"]
    assert 1 <= lines.count("P. ") <= audio_agent.MAX_PROGRESS_REPEATS + 1


def test_progress_every_is_zero_or_at_least_two_seconds():
    assert Settings(AGENT_AUDIO_PROGRESS_EVERY_S=0).AGENT_AUDIO_PROGRESS_EVERY_S == 0
    assert Settings(AGENT_AUDIO_PROGRESS_EVERY_S=2).AGENT_AUDIO_PROGRESS_EVERY_S == 2
    for bad in (0.5, 1.9, -1):
        with pytest.raises(ValidationError):
            Settings(AGENT_AUDIO_PROGRESS_EVERY_S=bad)


# ---- the NATS ask brain ------------------------------------------------------------------


class SlowPeer:
    def __init__(self, reply="The crew finished the migration.", delay=0.05):
        self.reply, self.delay, self.calls = reply, delay, []

    async def ask(self, text, *, timeout_s, meta=None):
        self.calls.append((text, timeout_s))
        await asyncio.sleep(self.delay)  # stands for a 30 s crew reply
        return self.reply

    async def close(self):
        pass


@pytest.mark.asyncio
async def test_a_nats_ask_gets_the_ask_timeout_and_a_long_reply_is_spoken():
    from voice_agent import audio_agent
    from voice_agent.brains import NatsBrain

    peer = SlowPeer()
    s = Settings(
        AGENT_BRAIN="audio",
        AGENT_BRAIN_INNER="nats",
        AGENT_BRAIN_TIMEOUT_S=12,
        AGENT_AUDIO_ASK_TIMEOUT_S=45,
        AGENT_AUDIO_ASK_BACKGROUND_S=0,
        AGENT_ACK_AFTER_S=0,
        AGENT_MSG_APOLOGY="Sorry!",
    )
    brain = NatsBrain(agent=peer, timeout_s=s.AGENT_BRAIN_TIMEOUT_S)
    agent, _close = audio_agent.build_audio_agent(s, brain=brain, call_id="c")
    agent._audio = FakeAudio([ASK], [Pcm(b"\x00\x00")])
    out = await run(agent)
    assert "Sorry!" not in out
    ((_, timeout_s),) = peer.calls
    assert timeout_s == 50.0  # the ask timeout plus the margin, not the 12 s of a chat turn
    assert brain._timeout_s == 12  # normal cascade turns keep the brain timeout
    assert agent._ask_brain._agent is peer


@pytest.mark.asyncio
async def test_an_ordinary_nats_turn_still_uses_the_brain_timeout():
    from voice_agent.brains import NatsBrain, Turn

    peer = SlowPeer("Hi.")
    brain = NatsBrain(agent=peer, timeout_s=12)
    _ = [c async for c in brain.reply([Turn("user", "hi")], call_id="c", turn_id=1, language=None)]
    assert peer.calls == [("hi", 12)]


# ---- STT closed with the call ------------------------------------------------------------


@pytest.mark.asyncio
async def test_closing_the_session_stt_closes_every_http_client_in_the_chain():
    s = Settings(AGENT_STT_PROVIDER="openrouter", AGENT_OPENROUTER_API_KEY=SecretStr(KEY))
    session = worker.build_session(s, vad=object())
    chain = session.stt
    assert isinstance(chain, FallbackBatchSTT) and not chain.primary._client.is_closed
    await chain.aclose()
    assert chain.primary._client.is_closed  # the hosted client


def test_the_entrypoint_registers_the_stt_close_with_the_call():
    import inspect

    assert "ctx.add_shutdown_callback(session.stt.aclose)" in inspect.getsource(worker.entrypoint)


@pytest.mark.asyncio
async def test_fallback_batch_stt_closes_both_children():
    closed = []

    class Child(stt.STT):
        def __init__(self, name):
            super().__init__(capabilities=stt.STTCapabilities(streaming=False, interim_results=False))
            self.name = name

        async def _recognize_impl(self, buffer, *, language=None, conn_options):  # pragma: no cover
            raise NotImplementedError

        async def aclose(self):
            closed.append(self.name)

    await FallbackBatchSTT(primary=Child("primary"), fallback=Child("fallback")).aclose()
    assert closed == ["primary", "fallback"]


# ---- hosted STT details ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_read_timeout_is_the_connect_options_timeout():
    seen = {}

    def handler(request):
        seen["timeout"] = request.extensions["timeout"]
        return httpx.Response(200, json={"text": "x"})

    await hosted(handler).recognize(buffer(), conn_options=APIConnectOptions(max_retry=0, timeout=7.0))
    assert seen["timeout"] == {"connect": 7.0, "read": 7.0, "write": 7.0, "pool": 7.0}


@pytest.mark.asyncio
async def test_an_empty_buffer_is_an_api_error_not_a_value_error():
    from livekit.agents import APIError

    with pytest.raises(APIError):
        await hosted(ok)._recognize_impl([], conn_options=ONCE)
