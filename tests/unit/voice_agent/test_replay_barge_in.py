"""Tests for the pure parts of scripts/replay_barge_in.py (no network, no VAD)."""

from __future__ import annotations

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


def test_resample_keeps_a_ramp_linear():
    ramp = np.linspace(0, 1, 1000, dtype=np.float32)
    out = rb.resample(ramp, 1000, 500)
    assert np.all(np.diff(out) > 0)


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
    assert [c[0] for c in a] == [c[0] for c in b]
    assert all(np.array_equal(x[3], y[3]) for x, y in zip(a, b, strict=True))
    labels = {c[1]: c[2] for c in a}
    assert labels == {"tv": False, "door": False, "dishes": False, "caller": True, "caller_over_tv": True}
    path = rb.write_synth_set(a, tmp_path)
    clips = rb.parse_manifest(path.read_text(), tmp_path)
    assert len(clips) == len(a) and all(c.path.exists() for c in clips)


def test_tv_is_quieter_than_the_caller():
    clips = {c[0]: c[3] for c in rb.synth_set(_fake_speak, "caller", "other", seed=1)}
    assert rb.rms(clips["tv_0"]) < rb.rms(clips["caller_0"]) * 0.5
