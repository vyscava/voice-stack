"""A permanent-looking render refusal must not be permanent (#39).

The renderer gave up on 401/402/403 for the life of the worker: a rotated key
or topped-up credits could not bring the voice back without a restart, even
though the fix happened outside the process.
"""

from __future__ import annotations

import time

import pytest

from voice_agent import audio_clips


@pytest.fixture(autouse=True)
def clean_state(monkeypatch):
    audio_clips._gave_up.clear()
    monkeypatch.setattr(audio_clips, "_thread", None)
    monkeypatch.setattr(audio_clips, "_last_start", 0.0)
    yield
    audio_clips._gave_up.clear()


def _settings(model="m", voice="v"):
    return type("S", (), {"AGENT_AUDIO_MODEL": model, "AGENT_AUDIO_VOICE": voice})()


def test_a_fresh_refusal_blocks_a_retry(monkeypatch):
    started: list[int] = []

    class _Thread:
        def start(self):
            started.append(1)

        def is_alive(self):
            return False

    monkeypatch.setattr(audio_clips.threading, "Thread", lambda **kw: _Thread())
    audio_clips._gave_up[("m", "v")] = time.monotonic()

    assert audio_clips.start_clip_render(_settings()) is None
    assert started == []


def test_a_refusal_older_than_the_ttl_is_retried(monkeypatch):
    started: list[int] = []

    class _Thread:
        def start(self):
            started.append(1)

        def is_alive(self):
            return False

    monkeypatch.setattr(audio_clips.threading, "Thread", lambda **kw: _Thread())
    audio_clips._gave_up[("m", "v")] = time.monotonic() - (audio_clips.GAVE_UP_TTL_S + 1)

    assert audio_clips.start_clip_render(_settings()) is not None
    assert started == [1]
    assert ("m", "v") not in audio_clips._gave_up  # the stale entry is dropped


def test_a_refusal_for_another_voice_does_not_block(monkeypatch):
    class _Thread:
        def start(self):
            pass

        def is_alive(self):
            return False

    monkeypatch.setattr(audio_clips.threading, "Thread", lambda **kw: _Thread())
    audio_clips._gave_up[("m", "other")] = time.monotonic()

    assert audio_clips.start_clip_render(_settings(voice="v")) is not None


def test_the_ttl_is_about_an_hour():
    """The intent is 'retry later', not 'retry immediately' and not 'never'."""
    assert 600 <= audio_clips.GAVE_UP_TTL_S <= 7200
