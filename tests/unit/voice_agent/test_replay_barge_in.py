"""Tests for the pure parts of scripts/replay_barge_in.py (no network, no VAD)."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from pathlib import Path

import httpx
import numpy as np
import pytest

_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "replay_barge_in.py"
_spec = importlib.util.spec_from_file_location("replay_barge_in", _SCRIPT)
assert _spec and _spec.loader
rb = importlib.util.module_from_spec(_spec)
sys.modules["replay_barge_in"] = rb
_spec.loader.exec_module(rb)


def test_resample_length_and_identity():
    x = np.sin(np.linspace(0, 20, 48000)).astype(np.float32)
    assert len(rb.resample(x, 48000, 16000)) == 16000
    assert len(rb.resample(x[:44100], 44100, 16000)) == 16000
    assert len(rb.resample(x[:8000], 8000, 16000)) == 16000
    assert np.array_equal(rb.resample(x, 48000, 48000), x)


def test_resample_low_passes_before_decimating():
    rate = 48000
    t = np.arange(rate) / rate

    def tone(hz: float) -> np.ndarray:
        return (0.5 * np.sin(2 * np.pi * hz * t)).astype(np.float32)

    keep = rb.resample(tone(1000), rate, 16000)
    alias = rb.resample(tone(15000), rate, 16000)  # above the output Nyquist: removed, not folded
    assert rb.rms(keep[2000:-2000]) == pytest.approx(0.5 / 2**0.5, rel=0.05)
    assert rb.rms(alias[2000:-2000]) < 0.05


@pytest.mark.parametrize("kind", ["door", "dishes"])
def test_transient_length_peak_and_determinism(kind):
    a = rb.synth_transient(kind, 0.3, np.random.default_rng(7))
    b = rb.synth_transient(kind, 0.3, np.random.default_rng(7))
    c = rb.synth_transient(kind, 0.3, np.random.default_rng(8))
    assert len(a) == int(round(rb.TRANSIENT_SECONDS[kind] * rb.VAD_RATE))
    assert float(np.abs(a).max()) == pytest.approx(0.3, rel=1e-5)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_transient_unknown_kind():
    with pytest.raises(ValueError):
        rb.synth_transient("thunder", 0.5, np.random.default_rng(0))


def test_wav_round_trip():
    x = (0.5 * np.sin(np.linspace(0, 50, 1600))).astype(np.float32)
    y, rate = rb.decode_wav(rb.encode_wav(x, 16000))
    assert rate == 16000
    assert np.allclose(x, y, atol=1e-3)


def test_manifest_parsing_resolves_relative_paths(tmp_path):
    text = json.dumps(
        [
            {"path": "a.wav", "expect_interrupt": False, "label": "tv"},
            {"path": "/abs/b.wav", "expect_interrupt": True},
        ]
    )
    clips = rb.parse_manifest(text, tmp_path)
    assert clips[0].path == tmp_path / "a.wav"
    assert clips[0].label == "tv" and clips[0].expect_interrupt is False and clips[0].name == "a"
    assert clips[1].path == Path("/abs/b.wav") and clips[1].label == ""


@pytest.mark.parametrize("bad", ['{"path": "a.wav"}', '[{"path": "a.wav"}]', '[{"expect_interrupt": true}]'])
def test_manifest_rejects_bad_entries(bad, tmp_path):
    with pytest.raises(ValueError):
        rb.parse_manifest(bad, tmp_path)


def test_transcribe_posts_multipart_and_reads_text():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = request.read()
        return httpx.Response(200, json={"text": " wait, stop "})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        text = rb.transcribe(client, "http://asr.test/v1/audio/transcriptions", "whisper-1", b"RIFFdata")
    assert text == "wait, stop"
    assert seen["url"] == "http://asr.test/v1/audio/transcriptions"
    assert b'name="file"' in seen["body"] and b'name="model"' in seen["body"] and b"whisper-1" in seen["body"]


def test_transcribe_raises_on_http_error():
    with httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500))) as client:
        with pytest.raises(httpx.HTTPStatusError):
            rb.transcribe(client, "http://asr.test/x", "m", b"x")


def test_replay_clip_records_an_error_instead_of_raising(tmp_path):
    spec = rb.ClipSpec(tmp_path / "missing.wav", False, "tv")
    out = rb.replay_clip(spec, object(), None, "http://x", "m", None)
    assert "FileNotFoundError" in out["error"]
    assert out["name"] == "missing"


def test_evaluate_skips_failed_clips_and_counts_distractor_minutes():
    clips = [
        {
            "name": "tv",
            "expect_interrupt": False,
            "duration_s": 30.0,
            "segments": [{"start_s": 1.0, "end_s": 3.0, "words": 5, "text": ""}],
        },
        {
            "name": "caller",
            "expect_interrupt": True,
            "duration_s": 30.0,
            "segments": [{"start_s": 1.0, "end_s": 1.4, "words": 2, "text": ""}],
        },
        {"name": "broken", "expect_interrupt": False, "error": "boom"},
    ]
    rows = rb.evaluate(clips, rb.make_grid([0.5, 1.0], [0, 3]))
    assert len(rows) == 4
    by = {(r["min_duration_s"], r["min_words"]): r for r in rows}
    assert by[(0.5, 0)]["false_per_min"] == pytest.approx(2.0)  # one false interrupt over half a minute
    assert by[(1.0, 3)]["false_interrupts"] == 1
    assert by[(0.5, 0)]["missed"] == 1  # the caller segment is 0.4 s
    assert "false/min" in rb.format_table(rows)


def _fake_speak(text: str, voice: str) -> np.ndarray:
    freq = 150.0 + 10.0 * (sum(map(ord, voice)) % 7)
    t = np.arange(int(0.05 * len(text) * rb.VAD_RATE)) / rb.VAD_RATE
    return np.sin(2 * np.pi * freq * t).astype(np.float32)


def test_synth_set_is_deterministic_and_labelled(tmp_path):
    a = rb.synth_set(_fake_speak, "caller", "other", seed=3)
    b = rb.synth_set(_fake_speak, "caller", "other", seed=3)
    assert [c.name for c in a] == [c.name for c in b]
    assert all(np.array_equal(x.samples, y.samples) for x, y in zip(a, b, strict=True))
    labels = {c.label: c.expect_interrupt for c in a}
    assert labels == {"tv": False, "door": False, "dishes": False, "caller": True, "caller_over_tv": True}
    path = rb.write_synth_set(a, tmp_path)
    clips = rb.parse_manifest(path.read_text(), tmp_path)
    assert len(clips) == len(a) and all(c.path.exists() for c in clips)


def test_tv_is_quieter_than_the_caller():
    clips = {c.name: c.samples for c in rb.synth_set(_fake_speak, "caller", "other", seed=1)}
    assert rb.rms(clips["tv_0"]) < rb.rms(clips["caller_0"]) * 0.5


def test_evaluate_uses_the_gate_duration_and_reports_no_rate_without_distractors():
    clip = {
        "name": "c",
        "expect_interrupt": True,
        "duration_s": 5.0,
        "segments": [{"start_s": 1.0, "end_s": 1.3, "gate_s": 0.85, "words": 0, "text": ""}],
    }
    rows = rb.evaluate([clip], rb.make_grid([0.8], [0]))
    assert rows[0]["caught"] == 1 and rows[0]["false_per_min"] is None
    assert "n/a" in rb.format_table(rows)


def test_manifest_caller_start():
    ok = json.dumps([{"path": "a.wav", "expect_interrupt": True, "caller_start_s": 1.5}])
    assert rb.parse_manifest(ok, Path("/m"))[0].caller_start_s == 1.5
    bad = json.dumps([{"path": "a.wav", "expect_interrupt": True, "caller_start_s": "x"}])
    with pytest.raises(ValueError):
        rb.parse_manifest(bad, Path("/m"))


def test_synth_records_the_caller_start_in_the_manifest(tmp_path):
    path = rb.write_synth_set(rb.synth_set(_fake_speak, "caller", "other", seed=3), tmp_path)
    specs = {c.name: c for c in rb.parse_manifest(path.read_text(), tmp_path)}
    assert specs["caller_over_tv_0"].caller_start_s == pytest.approx(1.5)
    assert specs["caller_0"].caller_start_s is None


def test_synth_skips_a_clip_whose_tts_fails(capsys):
    def flaky(text: str, voice: str) -> np.ndarray:
        if text == rb.CALLER_PHRASES[0] and voice == "caller":
            raise RuntimeError("tts down")
        return _fake_speak(text, voice)

    names = [c.name for c in rb.synth_set(flaky, "caller", "other", seed=3)]
    assert "caller_0" not in names and "caller_over_tv_0" not in names
    assert "caller_1" in names and "tv_0" in names and "door_0" in names
    assert "tts down" in capsys.readouterr().err


class _FakeStream:
    """Plays a script of VAD events once input ends."""

    def __init__(self, events):
        self._events = events

    def push_frame(self, frame):
        pass

    def end_input(self):
        pass

    async def aclose(self):
        pass

    def __aiter__(self):
        return self._gen()

    async def _gen(self):
        for ev in self._events:
            yield ev


def test_detect_speech_gate_includes_trailing_silence():
    from livekit.agents import vad as vad_api

    t = vad_api.VADEventType

    def ev(kind, ts, speech=0.0, silence=0.0):
        return vad_api.VADEvent(
            type=kind, samples_index=0, timestamp=ts, speech_duration=speech, silence_duration=silence
        )

    events = [
        ev(t.START_OF_SPEECH, 1.1, speech=0.1),
        ev(t.INFERENCE_DONE, 1.2, speech=0.2),
        ev(t.INFERENCE_DONE, 1.3, speech=0.3),
        # silence keeps the running speech duration growing until END
        *[ev(t.INFERENCE_DONE, 1.3 + 0.032 * k, speech=0.3 + 0.032 * k) for k in range(1, 18)],
        ev(t.END_OF_SPEECH, 1.9, speech=0.3, silence=0.57),
    ]

    class FakeVad:
        def stream(self):
            return _FakeStream(events)

    [(start, end, gate)] = asyncio.run(rb.detect_speech(FakeVad(), np.zeros(32000, dtype=np.float32)))
    assert start == pytest.approx(1.0)
    assert end == pytest.approx(1.33)
    assert gate == pytest.approx(0.3 + 0.032 * 17)
    assert gate - (end - start) > 0.5


def test_segment_words_use_the_livekit_tokenizer(tmp_path):
    from livekit.agents import vad as vad_api

    t = vad_api.VADEventType
    events = [
        vad_api.VADEvent(
            type=t.START_OF_SPEECH, samples_index=0, timestamp=0.6, speech_duration=0.1, silence_duration=0
        ),
        vad_api.VADEvent(
            type=t.END_OF_SPEECH, samples_index=0, timestamp=1.2, speech_duration=0.5, silence_duration=0.1
        ),
    ]

    class FakeVad:
        def stream(self):
            return _FakeStream(events)

    path = tmp_path / "c.wav"
    path.write_bytes(rb.encode_wav(np.zeros(16000, dtype=np.float32), 16000))
    transport = httpx.MockTransport(lambda r: httpx.Response(200, json={"text": "wait, stop - hold on"}))
    with httpx.Client(transport=transport) as client:
        out = rb.replay_clip(rb.ClipSpec(path, True, "caller"), FakeVad(), client, "http://x", "m", None)
    assert "error" not in out
    assert out["segments"][0]["words"] == 4
    assert out["segments"][0]["gate_s"] >= out["segments"][0]["end_s"] - out["segments"][0]["start_s"]


def test_resample_very_short_input_does_not_crash():
    for n in (1, 2, 3):
        out = rb.resample(np.full(n, 0.1, dtype=np.float32), 48000, 16000)
        assert len(out) == int(round(n * 16000 / 48000))


def test_synth_writes_a_matching_baseline_for_each_caller_over_tv_clip(tmp_path):
    clips = {c.name: c for c in rb.synth_set(_fake_speak, "caller", "other", seed=3)}
    mix, base = clips["caller_over_tv_0"], clips["caller_over_tv_0"].baseline
    assert base is not None and len(base) == len(mix.samples)
    assert clips["caller_0"].baseline is None
    # identical except for the caller: the difference is silent before the caller starts
    start = int(mix.caller_start_s * rb.VAD_RATE)
    assert np.array_equal(mix.samples[:start], base[:start])
    assert not np.array_equal(mix.samples, base)
    path = rb.write_synth_set(list(clips.values()), tmp_path)
    specs = {c.name: c for c in rb.parse_manifest(path.read_text(), tmp_path)}
    assert specs["caller_over_tv_0"].baseline == tmp_path / "caller_over_tv_0_baseline.wav"
    assert specs["caller_over_tv_0"].baseline.exists()
    assert "caller_over_tv_0_baseline" not in specs  # replayed through the mix, never scored alone


def test_evaluate_marks_a_clip_masked_when_the_baseline_triggers():
    seg = {"start_s": 0.0, "end_s": 4.0, "gate_s": 4.5, "words": 9, "text": ""}
    clip = {
        "name": "c",
        "expect_interrupt": True,
        "duration_s": 5.0,
        "caller_start_s": 1.5,
        "segments": [seg],
        "baseline_segments": [seg],
    }
    rows = rb.evaluate([clip], rb.make_grid([0.8], [2]))
    assert (rows[0]["caught"], rows[0]["masked"]) == (0, 1)
    assert "masked" in rb.format_table(rows)
