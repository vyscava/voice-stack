"""Tests for the barge-in gate model (voice_agent/barge_in.py)."""

from __future__ import annotations

import pytest

from voice_agent.barge_in import GateConfig, Segment, first_trigger, score, would_interrupt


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
    assert out["false_interrupts"] == 1  # at most one per clip: the first trigger stops the agent
    assert out["false_per_min"] == pytest.approx(2.0)
    assert out["caught"] == 1
    assert out["missed"] == 1


def test_trailing_silence_counts_toward_the_duration_gate():
    burst = Segment(start_s=1.0, end_s=1.3, words=0, gate_duration_s=0.85)
    assert would_interrupt(burst, GateConfig(0.8, 0))
    trimmed_only = Segment(start_s=1.0, end_s=1.3, words=0)
    assert not would_interrupt(trimmed_only, GateConfig(0.8, 0))


def test_words_accumulate_across_the_segments_of_a_turn():
    segments = [seg(1.0, 1, start=0.0), seg(1.0, 1, start=3.0)]
    assert first_trigger(segments, GateConfig(0.5, 2)) is segments[1]
    assert first_trigger(segments, GateConfig(0.5, 3)) is None


def test_short_segment_with_enough_turn_words_still_needs_duration():
    segments = [seg(1.0, 5, start=0.0), seg(0.2, 0, start=3.0)]
    assert first_trigger(segments, GateConfig(0.9, 3)) is segments[0]
    assert first_trigger([segments[1]], GateConfig(0.9, 0)) is None


def test_caller_over_background_needs_the_callers_own_speech():
    tv_only = [Segment(0.0, 4.0, words=8)]  # ends well after the caller start but is the TV
    cfg = GateConfig(0.8, 2)
    # TV segment ending before the caller cuts in is ignored, and its words do not count
    assert first_trigger(tv_only, cfg, caller_start_s=5.0) is None
    ends_too_early = [Segment(0.0, 1.5, words=8, gate_duration_s=2.0)]
    assert first_trigger(ends_too_early, cfg, caller_start_s=1.0) is None  # ends before 1.0 + 0.8
    overlapping = [Segment(0.0, 4.0, words=8), Segment(5.0, 7.0, words=3)]
    assert first_trigger(overlapping, cfg, caller_start_s=4.5) is overlapping[1]
    out = score([("c", True, overlapping[:1])], cfg, 1.0, caller_starts={"c": 4.5})
    assert out["missed"] == 1


def test_score_expected_clip_with_several_triggers_is_one_catch():
    out = score([("c", True, [seg(1.0, 3), seg(1.0, 3, start=4.0)])], GateConfig(0.5, 0), 0.0)
    assert out["caught"] == 1
    assert out["missed"] == 0


def test_score_without_distractor_minutes_reports_no_rate():
    out = score([("tv", False, [seg(2.0, 5)])], GateConfig(0.5, 0), 0.0)
    assert out["false_interrupts"] == 1
    assert out["false_per_min"] is None


def test_score_clip_with_no_segments_is_missed_when_expected():
    out = score([("c", True, [])], GateConfig(0.5, 0), 1.0)
    assert out["missed"] == 1


def test_merged_tv_and_caller_segment_is_masked_when_the_baseline_also_triggers():
    cfg = GateConfig(0.8, 2)
    caller_start = 1.5
    merged = [Segment(0.0, 4.0, words=9, gate_duration_s=4.5)]  # TV from 0 s, caller from 1.5 s, one segment
    baseline = [Segment(0.0, 3.0, words=7, gate_duration_s=3.5)]
    out = score([("c", True, merged)], cfg, 1.0, {"c": caller_start}, {"c": baseline})
    assert (out["caught"], out["masked"], out["missed"]) == (0, 1, 0)


def test_caller_clip_is_caught_when_the_baseline_stays_quiet():
    cfg = GateConfig(0.8, 2)
    merged = [Segment(0.0, 4.0, words=9, gate_duration_s=4.5)]
    quiet_baseline = [Segment(0.0, 0.4, words=1, gate_duration_s=0.9)]
    out = score([("c", True, merged)], cfg, 1.0, {"c": 1.5}, {"c": quiet_baseline})
    assert (out["caught"], out["masked"]) == (1, 0)
    without = score([("c", True, merged)], cfg, 1.0, {"c": 1.5})
    assert without["caught"] == 1  # no baseline given: the old behaviour


def test_a_missed_clip_is_not_masked():
    out = score([("c", True, [])], GateConfig(0.8, 0), 1.0, {"c": 1.0}, {"c": [Segment(0, 3, 5)]})
    assert (out["missed"], out["masked"]) == (1, 0)
