"""A pure model of the agent's barge-in gate.

While the agent speaks, LiveKit interrupts it when the VAD reports speech that
has lasted at least ``min_duration_s`` seconds and, if ``min_words`` is above
zero, the transcript so far holds at least ``min_words`` words. This module
reproduces that decision on recorded speech segments so a setting can be
evaluated offline (see scripts/replay_barge_in.py). It does no I/O.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GateConfig:
    min_duration_s: float
    min_words: int


@dataclass(frozen=True)
class Segment:
    """One VAD speech segment and the number of words STT produced for it."""

    start_s: float
    end_s: float
    words: int

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


def would_interrupt(seg: Segment, cfg: GateConfig) -> bool:
    if seg.duration_s < cfg.min_duration_s:
        return False
    return cfg.min_words == 0 or seg.words >= cfg.min_words


def score(
    results: list[tuple[str, bool, list[Segment]]],
    cfg: GateConfig,
    minutes_of_distractor: float,
) -> dict:
    """Score one config over replayed clips.

    ``results`` holds (clip name, expected_interrupt, segments). Every triggering
    segment in a clip that must not interrupt is one false interrupt. A clip that
    must interrupt is caught when any of its segments triggers, else missed.
    """
    false_interrupts = 0
    caught = 0
    missed = 0
    for _name, expected, segments in results:
        triggers = sum(1 for seg in segments if would_interrupt(seg, cfg))
        if expected:
            if triggers:
                caught += 1
            else:
                missed += 1
        else:
            false_interrupts += triggers
    per_min = false_interrupts / minutes_of_distractor if minutes_of_distractor > 0 else 0.0
    return {
        "false_interrupts": false_interrupts,
        "false_per_min": per_min,
        "missed": missed,
        "caught": caught,
    }
