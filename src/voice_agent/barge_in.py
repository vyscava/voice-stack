"""A pure model of the agent's barge-in gate.

While the agent speaks, LiveKit (1.8.x) runs this check on every VAD inference
event: if the VAD's running speech duration is at least ``min_duration_s`` it
asks to interrupt, and when ``min_words`` is above zero the interruption goes
ahead only if the transcript accumulated so far in the turn holds at least that
many words. This module reproduces that decision on recorded speech so a
setting can be evaluated offline (see scripts/replay_barge_in.py). It does no I/O.

Two details matter and are modelled on purpose:

* The duration is the VAD's running speech duration, which keeps growing
  through the trailing silence until the end-of-speech event (about
  ``min_silence_duration`` later), so a 0.3 s burst reaches roughly 0.85 s.
  ``Segment.gate_duration_s`` carries that figure; ``start_s``/``end_s`` are
  the trimmed span, kept for reporting.
* The word count is the transcript accumulated across the turn, not per VAD
  segment. The replay treats each clip as one turn in which the agent is
  speaking, so words accumulate across the clip's segments in order.

What the model does NOT cover: whether the agent is speaking at all (the check
only matters then), ``allow_interruptions`` being off, the echo canceller's
warm-up window, the adaptive/overlap-speech interruption path, and the timing
of interim transcripts (here a segment's words are assumed available by the
time it is judged, which favours the gate letting a real interruption through).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GateConfig:
    min_duration_s: float
    min_words: int


@dataclass(frozen=True)
class Segment:
    """One VAD speech segment and the number of words STT produced for it.

    ``gate_duration_s`` is the VAD's running speech duration at its peak
    (trailing silence included); when None the trimmed span is used.
    """

    start_s: float
    end_s: float
    words: int
    gate_duration_s: float | None = None

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s

    @property
    def gated_s(self) -> float:
        return self.duration_s if self.gate_duration_s is None else self.gate_duration_s


def would_interrupt(seg: Segment, cfg: GateConfig, turn_words: int | None = None) -> bool:
    """The gate for one segment; ``turn_words`` is the words so far in the turn (default: the segment's own)."""
    if seg.gated_s < cfg.min_duration_s:
        return False
    words = seg.words if turn_words is None else turn_words
    return cfg.min_words == 0 or words >= cfg.min_words


def first_trigger(segments: list[Segment], cfg: GateConfig, caller_start_s: float | None = None) -> Segment | None:
    """The first segment of a turn that stops the agent, or None.

    Words accumulate across segments. With ``caller_start_s`` (a caller speaking
    over background speech) only segments ending after the caller started count:
    their words are the only ones accumulated, and a trigger counts only when
    its segment ends after ``caller_start_s + min_duration_s``.
    """
    words = 0
    for seg in segments:
        if caller_start_s is not None and seg.end_s <= caller_start_s:
            continue
        words += seg.words
        if not would_interrupt(seg, cfg, words):
            continue
        if caller_start_s is None or seg.end_s > caller_start_s + cfg.min_duration_s:
            return seg
    return None


def score(
    results: list[tuple[str, bool, list[Segment]]],
    cfg: GateConfig,
    minutes_of_distractor: float,
    caller_starts: dict[str, float] | None = None,
    baselines: dict[str, list[Segment]] | None = None,
) -> dict:
    """Score one config over replayed clips.

    ``results`` holds (clip name, expected_interrupt, segments). A clip that must
    not interrupt gives at most one false interrupt (the first trigger stops the
    agent). A clip that must interrupt is caught when ``first_trigger`` finds one,
    else missed; ``caller_starts`` maps clip names to when the caller began
    speaking over background speech.

    ``baselines`` maps such a clip to the segments of the same background without
    the caller. The VAD merges background and caller into one segment, so a
    trigger on the mix is meaningful only if the background alone does not
    trigger under the same config; if it does, the clip is "masked", neither
    caught nor missed. ``false_per_min`` is None without distractor minutes.
    """
    caller_starts = caller_starts or {}
    baselines = baselines or {}
    false_interrupts = caught = missed = masked = 0
    for name, expected, segments in results:
        trigger = first_trigger(segments, cfg, caller_starts.get(name) if expected else None)
        if expected:
            if not trigger:
                missed += 1
            elif name in baselines and first_trigger(baselines[name], cfg):
                masked += 1
            else:
                caught += 1
        elif trigger:
            false_interrupts += 1
    per_min = false_interrupts / minutes_of_distractor if minutes_of_distractor > 0 else None
    return {
        "false_interrupts": false_interrupts,
        "false_per_min": per_min,
        "missed": missed,
        "caught": caught,
        "masked": masked,
    }
