"""The per-turn log line and the barge-in lines: fields pinned, counts only, never any text."""

from __future__ import annotations

import asyncio
import logging
import re
from types import SimpleNamespace

import pytest
from livekit import rtc
from livekit.agents.voice.agent_activity import _SpeechHandleContextVar

from tests.unit.voice_agent.audio_fakes import FakeAudio, chat_ctx, failing
from tests.unit.voice_agent.test_audio_agent import ASK, Inner, make, run, text_stream
from tests.unit.voice_agent.test_worker import ScriptedBrain, _settings
from voice_agent import turn_log, worker
from voice_agent.audio_brain import Pcm, Transcript
from voice_agent.turn_log import BargeInLog, fields_line

SECRET_ANSWER = "TOPSECRET-ANSWER words"
SECRET_USER = "TOPSECRET-USER spoken words here"
PCM_100MS = b"\x01\x00" * 2400


@pytest.fixture(autouse=True)
def _logs(caplog, monkeypatch):
    caplog.set_level(logging.INFO, logger="voice_agent")
    monkeypatch.setattr(turn_log, "INTERRUPT_LOG_DELAY_S", 0.0)


def lines(caplog, prefix="turn "):
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith(prefix)]


def parse(line: str) -> dict[str, str]:
    return dict(re.findall(r"(\w+)=(\S+)", line))


@pytest.fixture
def fake_tts(monkeypatch):
    async def tts(self, text, model_settings):
        _ = [t async for t in text]
        yield rtc.AudioFrame(b"\x00\x00" * 480, 24000, 1, 480)

    monkeypatch.setattr(worker.VoiceAgent, "tts_node", tts)


async def play(agent):
    return [f async for f in agent.tts_node(text_stream("the transcript"), None)]


def test_fields_line_formats_floats_none_and_spaces():
    assert fields_line("turn", a=1.234, b=None, c="x y", d=True) == "turn a=1.23 b=- c=x_y d=True"


@pytest.mark.asyncio
async def test_a_completed_audio_turn_logs_every_field_once(caplog):
    agent = make(FakeAudio([Transcript(SECRET_ANSWER), Pcm(PCM_100MS)]))
    await run(agent)
    assert lines(caplog) == []  # not over until tts_node has played it
    await play(agent)
    (line,) = lines(caplog)
    f = parse(line)
    assert f["call_id"] == "c" and f["turn_id"] == "1" and f["mode"] == "audio" and f["rounds"] == "0"
    assert float(f["first_audio_s"]) >= 0
    assert f["audio_in_s"] == "0.10" and f["audio_played_s"] == "0.10"
    assert f["end"] == "complete" and f["interrupted_by"] == "-" and f["user_words"] == "-"


@pytest.mark.asyncio
async def test_a_tool_turn_counts_its_rounds(caplog):
    agent = make(FakeAudio([ASK], [Transcript("Yes."), Pcm(PCM_100MS)]), Inner("It finished."), AGENT_ACK_AFTER_S=0)
    await run(agent)
    await play(agent)
    assert parse(lines(caplog)[0])["rounds"] == "1"


@pytest.mark.asyncio
async def test_an_interrupted_turn_logs_played_less_than_received_the_source_and_a_word_count(caplog):
    handle = SimpleNamespace(interrupted=False, _interrupt_source=None)
    token = _SpeechHandleContextVar.set(handle)
    try:
        agent = make(FakeAudio([Transcript(SECRET_ANSWER), Pcm(PCM_100MS)]))
        await run(agent)
        gen = agent.tts_node(text_stream("t"), None)
        await gen.__anext__()  # one 20 ms frame is out
        agent.note_user_transcript(SECRET_USER)  # the words that caused it
        handle.interrupted, handle._interrupt_source = True, "audio_activity"
        await gen.aclose()
    finally:
        _SpeechHandleContextVar.reset(token)
    (line,) = lines(caplog)
    f = parse(line)
    assert f["end"] == "interrupted" and f["interrupted_by"] == "audio_activity"
    assert f["user_words"] == "4" and f["audio_in_s"] == "0.10" and f["audio_played_s"] == "0.02"


@pytest.mark.asyncio
async def test_a_turn_cancelled_before_its_speech_started_logs_from_llm_node(caplog):
    handle = SimpleNamespace(interrupted=True, _interrupt_source="user_turn")
    token = _SpeechHandleContextVar.set(handle)
    try:
        agent = make(FakeAudio([Transcript("x"), Pcm(PCM_100MS), 5.0]))
        gen = agent.llm_node(chat_ctx(("user", "hi")), None, None)
        await gen.__anext__()
        await gen.aclose()  # barged in before any tts_node claimed the channel
    finally:
        _SpeechHandleContextVar.reset(token)
    (line,) = lines(caplog)
    assert parse(line)["end"] == "interrupted" and parse(line)["audio_played_s"] == "0.00"


@pytest.mark.asyncio
async def test_a_fallback_turn_logs_mode_fallback_once_not_a_cascade_line_too(caplog, fake_tts):
    agent = make(FakeAudio(failing()), Inner("Cascade answer."), AGENT_ACK_AFTER_S=0)
    await run(agent)
    await play(agent)
    (line,) = lines(caplog)
    f = parse(line)
    assert f["mode"] == "fallback" and f["end"] == "fallback" and f["audio_in_s"] == "0.00"


@pytest.mark.asyncio
async def test_a_failure_after_audio_began_is_end_error(caplog):
    from voice_agent.audio_brain import AudioError

    agent = make(FakeAudio([Transcript("Half"), Pcm(PCM_100MS), AudioError("dropped")]))
    await run(agent)
    await play(agent)
    assert parse(lines(caplog)[0])["end"] == "error"


@pytest.mark.asyncio
async def test_a_stale_channel_is_logged_when_the_next_turn_replaces_it(caplog):
    agent = make(FakeAudio([Pcm(PCM_100MS)], [Pcm(PCM_100MS)]))
    await run(agent)  # no tts_node ever ran
    assert lines(caplog) == []
    await run(agent)
    assert len(lines(caplog)) == 1 and parse(lines(caplog)[0])["turn_id"] == "1"


@pytest.mark.asyncio
async def test_the_sticky_cascade_logs_a_cascade_line(caplog, fake_tts):
    agent = make(FakeAudio(failing(), failing(), failing()), Inner("Cascade."), AGENT_ACK_AFTER_S=0)
    for _ in range(3):
        await run(agent)
        await play(agent)
    caplog.clear()
    await run(agent)  # the fourth: cascade for the rest of the call
    (line,) = lines(caplog)
    assert parse(line)["mode"] == "cascade" and parse(line)["end"] == "complete"


@pytest.mark.asyncio
async def test_a_plain_cascade_turn_logs_mode_cascade(caplog):
    agent = worker.VoiceAgent(brain=ScriptedBrain("Hello there."), settings=_settings(), call_id="call-x")
    _ = [c async for c in agent.llm_node(chat_ctx(("user", "hi")), None, None)]
    (line,) = lines(caplog)
    f = parse(line)
    assert f["call_id"] == "call-x" and f["turn_id"] == "1" and f["mode"] == "cascade" and f["end"] == "complete"
    assert f["rounds"] == "0" and float(f["first_audio_s"]) >= 0


@pytest.mark.asyncio
async def test_no_transcript_or_answer_text_ever_reaches_the_log(caplog):
    handle = SimpleNamespace(interrupted=True, _interrupt_source="audio_activity")
    token = _SpeechHandleContextVar.set(handle)
    try:
        inner = Inner(SECRET_ANSWER)
        agent = make(FakeAudio([ASK], [Transcript(SECRET_ANSWER), Pcm(PCM_100MS)]), inner, AGENT_ACK_AFTER_S=0)
        agent.note_user_transcript(SECRET_USER)
        await agent_run(agent)
    finally:
        _SpeechHandleContextVar.reset(token)
    bl = BargeInLog("c")
    bl.agent_state("speaking")
    bl.user_state("speaking")
    bl.false_interruption(True)
    assert lines(caplog)  # something was logged
    assert "TOPSECRET" not in caplog.text and "words" not in caplog.text.replace("user_words", "")


async def agent_run(agent):
    await run(agent)
    await play(agent)
    await asyncio.sleep(0)


# ---- barge-ins --------------------------------------------------------------------------


def test_a_barge_in_logs_how_long_the_agent_had_been_speaking_and_its_classification(caplog):
    now = {"t": 100.0}
    bl = BargeInLog("call-x", clock=lambda: now["t"])
    bl.user_state("speaking")  # nobody was speaking: not a barge-in
    assert lines(caplog, "barge_in") == []
    bl.agent_state("speaking")
    now["t"] = 102.5
    bl.user_state("speaking")
    (line,) = lines(caplog, "barge_in ")
    assert parse(line) == {"call_id": "call-x", "n": "1", "agent_speaking_s": "2.50"}
    bl.false_interruption(resumed=True)
    (classified,) = lines(caplog, "barge_in_classified")
    assert parse(classified) == {"call_id": "call-x", "n": "1", "false": "True", "resumed": "True"}
    bl.agent_state("listening")
    bl.user_state("speaking")
    assert len(lines(caplog, "barge_in ")) == 1


def test_the_worker_wires_the_false_interruption_event_and_transcript_counts():
    import inspect

    src = inspect.getsource(worker.entrypoint)
    assert 'session.on("agent_false_interruption")' in src and "barge_log.user_state" in src
    assert "note_user_transcript" in src
