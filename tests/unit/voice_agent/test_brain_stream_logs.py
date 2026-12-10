"""A malformed stream chunk must be diagnosable without its text (#47).

These chunks carry the model's reply, so a preview in the log is conversation
content written to disk. The log line has to be useful enough to fix a broken
stream: length, and what kind of parse failure it was.
"""

from __future__ import annotations

import logging

import pytest

from voice_agent import brains

SECRET = "the caller said their bank code is 1234"


def test_unreadable_chunk_logs_shape_not_text(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger=brains.logger.name):
        assert brains._delta_content(SECRET) is None
    assert SECRET not in caplog.text
    assert "not JSON" in caplog.text
    assert f"{len(SECRET)} chars" in caplog.text


def test_unreadable_tool_event_logs_shape_not_text(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger=brains.logger.name):
        assert brains._tool_progress(SECRET) is None
    assert SECRET not in caplog.text
    assert "not JSON" in caplog.text


def test_a_valid_but_wrong_shaped_chunk_also_hides_its_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Valid JSON is still reply text when the shape is wrong."""
    payload = '{"choices": "not-a-list"}'
    with caplog.at_level(logging.WARNING, logger=brains.logger.name):
        assert brains._delta_content(payload) is None
    assert "not-a-list" not in caplog.text
    assert "unexpected shape" in caplog.text


@pytest.mark.parametrize("chunk", ["secret reply text", "{" * 40, '{"choices": []}'])
def test_the_note_never_contains_the_chunk(chunk: str) -> None:
    note = brains._chunk_note(chunk)
    assert chunk not in note
    assert f"{len(chunk)} chars" in note
