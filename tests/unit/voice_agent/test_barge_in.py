"""Tests for the barge-in gate model (voice_agent/barge_in.py)."""

from __future__ import annotations

import pytest

from voice_agent.barge_in import GateConfig, Segment, score, would_interrupt


def seg(duration: float, words: int, start: float = 1.0) -> Segment:
    return Segment(start_s=start, end_s=start + duration, words=words)


def test_duration_equal_to_minimum_triggers():
    assert would_interrupt(seg(0.5, 3), GateConfig(0.5, 2))


def test_duration_just_below_minimum_does_not_trigger():
    assert not would_interrupt(seg(0.49, 3), GateConfig(0.5, 2))


def test_words_equal_to_minimum_triggers():
    assert would_interrupt(seg(1.0, 2), GateConfig(0.5, 2))


def test_words_below_minimum_does_not_trigger():
    assert not would_interrupt(seg(1.0, 1), GateConfig(0.5, 2))


def test_min_words_zero_ignores_the_transcript():
    assert would_interrupt(seg(0.8, 0), GateConfig(0.8, 0))
    assert not would_interrupt(seg(0.79, 9), GateConfig(0.8, 0))


def test_score_counts_false_missed_and_caught():
    cfg = GateConfig(0.8, 2)
    results = [
        ("tv", False, [seg(2.0, 6), seg(0.3, 1), seg(1.0, 3, start=5.0)]),
        ("door", False, [seg(0.4, 0)]),
        ("caller", True, [seg(1.2, 2)]),
        ("quiet-caller", True, [seg(0.5, 2)]),
    ]
    out = score(results, cfg, minutes_of_distractor=0.5)
    assert out["false_interrupts"] == 2
    assert out["false_per_min"] == pytest.approx(4.0)
    assert out["caught"] == 1
    assert out["missed"] == 1


def test_score_expected_clip_with_several_triggers_is_one_catch():
    out = score([("c", True, [seg(1.0, 3), seg(1.0, 3, start=4.0)])], GateConfig(0.5, 0), 0.0)
    assert out["caught"] == 1
    assert out["missed"] == 0


def test_score_without_distractor_minutes_reports_zero_rate():
    out = score([("tv", False, [seg(2.0, 5)])], GateConfig(0.5, 0), 0.0)
    assert out["false_interrupts"] == 1
    assert out["false_per_min"] == 0.0


def test_score_clip_with_no_segments_is_missed_when_expected():
    out = score([("c", True, [])], GateConfig(0.5, 0), 1.0)
    assert out["missed"] == 1
