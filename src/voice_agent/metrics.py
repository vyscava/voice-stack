"""Prometheus metrics for the voice agent.

The question these answer is "where did the time go?" A call that feels slow
can be slow in four different places, with four different fixes:

* ``eou``              waiting to be sure the caller stopped talking
* ``stt``              transcribing what they said (streaming: flush to final)
* ``brain_first_text`` the brain's first words
* ``tts_first_audio``  synthesis of the first audio

Jobs run as threads in this process (see worker.py), so these module-level
metrics are what /metrics serves.
"""

from __future__ import annotations

from typing import Any

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

STAGE_SECONDS = Histogram(
    "voice_agent_stage_seconds",
    "Latency of each stage of a turn.",
    ["stage"],
    buckets=(0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5, 10, 20),
)
INPUT_PEAK = Histogram(
    "voice_agent_input_peak",
    "Peak level (0..1 of full scale) of each caller audio frame, before any input gain; recorded only while the "
    "noise filter runs. Frames near 1 are clipping.",
    buckets=(0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0),
)
TURNS = Counter("voice_agent_turns_total", "Turns answered, by outcome.", ["outcome"])
BRAIN_FAILURES = Counter("voice_agent_brain_failures_total", "Brain replies replaced by an apology, by kind.", ["kind"])
BARGE_INS = Counter("voice_agent_barge_ins_total", "Times the caller started talking while the agent spoke.")
CALLS = Counter("voice_agent_calls_total", "Calls started.")
OUTBOUND_CALLS = Counter("voice_agent_outbound_calls_total", "Outbound calls, by result.", ["result"])
NOISE_FILTER_SECONDS = Histogram(
    "voice_agent_noise_filter_seconds",
    "Time the noise filter spent on one input frame.",
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1),
)
NOISE_FILTER_FAILURES = Counter(
    "voice_agent_noise_filter_failures_total",
    "Calls whose noise filter was switched off (raw audio passed through), by reason (load, error, format, no_input).",
    ["reason"],
)
OUTBOUND_OPENINGS = Counter(
    "voice_agent_outbound_openings_total",
    "Openings spoken on answered outbound calls, by source (brain, fallback).",
    ["source"],
)
FILLERS = Counter("voice_agent_fillers_total", "Lines the agent said itself before the brain spoke, by kind.", ["kind"])
STT_STREAM_FALLBACKS = Counter(
    "voice_agent_stt_stream_fallbacks_total",
    "Calls that switched from streaming ASR to batch STT, by reason (busy, disabled, connect, stall, error).",
    ["reason"],
)
STT_PRIMARY_FALLBACKS = Counter(
    "voice_agent_stt_primary_fallbacks_total",
    "Utterances the primary batch ASR failed (timeout or error) and the fallback ASR transcribed instead.",
    ["reason"],
)
STT_REQUESTS = Counter(
    "voice_agent_stt_requests_total",
    "Batch utterances transcribed, by which ASR answered (primary, fallback). Only with AGENT_ASR_PRIMARY_URL set.",
    ["service"],
)
# Every label exists at 0 from the start: increase() needs a sample before the
# first event, or the first fallback after a (re)start is never counted and an
# alert on "2 in 30m" really fires on the third.
for _reason in ("timeout", "error"):
    STT_PRIMARY_FALLBACKS.labels(reason=_reason)
for _service in ("primary", "fallback"):
    STT_REQUESTS.labels(service=_service)
SESSION_RESETS = Counter(
    "voice_agent_session_resets_total",
    "Brain sessions replaced, by why: spoken (the caller asked), ttl (idle), length (the request cap).",
    ["reason"],
)
CALLER_ASSERTIONS = Counter(
    "voice_agent_caller_assertions_total",
    "Requests to /token that named a caller, by result: accepted, rejected (bad or unset token, bad name).",
    ["result"],
)
for _why in ("spoken", "ttl", "length"):
    SESSION_RESETS.labels(reason=_why)
for _result in ("accepted", "rejected"):
    CALLER_ASSERTIONS.labels(result=_result)
AUDIO_TURNS = Counter(
    "voice_agent_audio_turns_total",
    "Turns of AGENT_BRAIN=audio, by outcome: audio (the model spoke), tool (it asked the inner brain first), "
    "fallback (answered by the text brain), error (failed after audio began, or the inner brain failed).",
    ["outcome"],
)
for _outcome in ("audio", "tool", "fallback", "error"):
    AUDIO_TURNS.labels(outcome=_outcome)
BACKGROUND_ASKS = Counter(
    "voice_agent_background_asks_total",
    "ask_assistant requests that outlasted the ask timeout and kept running in the background, by outcome: "
    "started, answered, failed (the inner brain errored), expired (AGENT_AUDIO_ASK_BACKGROUND_S), "
    "cancelled (the call ended first), repeat (the same question while it was running: no new request), "
    "busy (too many asks in flight: no new request).",
    ["outcome"],
)
for _outcome in ("started", "answered", "failed", "expired", "cancelled", "repeat", "busy"):
    BACKGROUND_ASKS.labels(outcome=_outcome)
LATE_ANSWERS = Counter(
    "voice_agent_late_answers_total",
    "Late answers of background asks, by state: returned, played (said to the end), undelivered (its delivery "
    "turns kept failing), missed (the call ended first: kept for the caller's next call), restored (brought into "
    "the next call).",
    ["state"],
)
for _state in ("returned", "played", "undelivered", "missed", "restored"):
    LATE_ANSWERS.labels(state=_state)
AUDIO_CLIPS = Counter(
    "voice_agent_audio_clips_total",
    "Fixed lines of an audio-mode call, by how they were spoken: cached (audio model voice) or tts (no clip yet).",
    ["source"],
)
for _source in ("cached", "tts"):
    AUDIO_CLIPS.labels(source=_source)
TOOL_TURNS = Counter(
    "voice_agent_tool_turns_total",
    "Turns where the brain ran a tool, by whether it spoke before the first tool (preamble yes/no).",
    ["preamble"],
)
for _preamble in ("yes", "no"):
    TOOL_TURNS.labels(preamble=_preamble)

# LiveKit's session "error" events. A TTS failing every request leaves the
# caller in silence while the process looks healthy; this is how that shows.
ERRORS = Counter(
    "voice_agent_errors_total",
    "Errors LiveKit reported during calls, by component (tts, stt, brain, other) and recoverability.",
    ["component", "recoverable"],
)
_ERROR_COMPONENTS = {"tts_error": "tts", "stt_error": "stt", "llm_error": "brain"}

_STAGE_FIELDS = {
    "eou_metrics": ("end_of_utterance_delay", "eou"),
    "stt_metrics": ("duration", "stt"),
    "tts_metrics": ("ttfb", "tts_first_audio"),
}


def record_livekit_metrics(m: Any) -> None:
    """Feed one LiveKit ``metrics_collected`` payload into the stage histogram."""
    field_stage = _STAGE_FIELDS.get(getattr(m, "type", ""))
    if field_stage is None:
        return
    field, stage = field_stage
    value = getattr(m, field, None)
    if isinstance(value, int | float) and value > 0:
        STAGE_SECONDS.labels(stage=stage).observe(float(value))


def record_error(ev: Any) -> None:
    """Count one LiveKit ``error`` event (its ``error`` is a TTSError, STTError, LLMError or other)."""
    err = getattr(ev, "error", None)
    component = _ERROR_COMPONENTS.get(getattr(err, "type", ""), "other")
    recoverable = getattr(err, "recoverable", None)
    label = "unknown" if recoverable is None else str(bool(recoverable)).lower()
    ERRORS.labels(component=component, recoverable=label).inc()


def render() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST
