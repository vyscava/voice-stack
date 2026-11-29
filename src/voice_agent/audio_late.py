"""Late answers of AGENT_BRAIN=audio: ask_assistant requests whose outcome comes after their turn.

Every late answer gets one log line per state (``late_answer call_id= ask= state=``) and a count in
``voice_agent_late_answers_total{state}``:

* ``returned``: the background request came back (with an answer, or with why there is none);
* ``played``: a delivery turn said it to the end;
* ``undelivered``: its delivery turns were interrupted or failed MAX_DELIVERY_TRIES times;
* ``missed``: the call ended before it was said (or while the request still ran): kept for the caller's next call;
* ``restored``: brought into the caller's next call, to be told after the greeting.

Missed answers are kept in memory per caller (the SIP phone number), for AGENT_AUDIO_MISSED_TTL_S: a restart
of the agent forgets them, and a caller without a known number keeps none.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any

from voice_agent import metrics

logger = logging.getLogger("voice_agent")

DUPLICATE_OVERLAP = 0.6  # word overlap from which a new question is the one already running
MAX_MISSED_PER_CALLER = 5

# Tool results the talking model reads (never spoken as they are): it says the gist in its own voice.
LATE_ANSWER = "The answer to the earlier request arrived just now. Tell the caller. Answer: {answer}"
LATE_FAILURE = "The earlier request ended without an answer ({why}). Tell the caller briefly that it did not work."
MISSED_ANSWER = (
    "In the caller's previous call they asked this and the answer came after the call ended. Tell them now, "
    "briefly, that this is from their last call. Answer: {answer}"
)
MISSED_FAILURE = (
    "In the caller's previous call they asked this and it never got an answer ({why}). Tell them now, briefly, "
    "and offer to ask again."
)
STILL_RUNNING = "it was still running when the call ended"


class LateAnswer:
    """A background ask's outcome waiting to be told: an answer, or why there is none."""

    def __init__(
        self, question: str, *, ask_no: int, answer: str | None = None, why: str | None = None, missed: bool = False
    ) -> None:
        self.question = question
        self.ask_no = ask_no
        self.answer = answer
        self.why = why
        self.missed = missed  # from an earlier call of this caller
        self.tries = 0  # delivery turns that did not get it said

    @property
    def result(self) -> str:
        """The tool result the delivery turn's model reads."""
        if self.answer is not None:
            return (MISSED_ANSWER if self.missed else LATE_ANSWER).format(answer=self.answer)
        return (MISSED_FAILURE if self.missed else LATE_FAILURE).format(why=self.why or "no answer")


def log_state(call_id: str, item: LateAnswer, state: str) -> None:
    metrics.LATE_ANSWERS.labels(state=state).inc()
    logger.info(f"late_answer call_id={call_id} ask={item.ask_no} state={state} tries={item.tries}")


# Words that carry no subject: without them "can you tell me the latest MRs Chronos worked on" and "what were
# the latest MRs Chronos did" are the same question.
_FILLER = frozenset(
    "a an and are about any ask can could did do does for from give has have he her him his how i if in is it its "
    "me my of on or please s she tell that the their them they this to was we were what when where which who why "
    "will with would you your".split()
)


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower())) - _FILLER


def same_question(a: str, b: str) -> bool:
    """Whether two questions ask the same thing: most of their words are shared (Jaccard)."""
    wa, wb = _words(a), _words(b)
    if not wa or not wb:
        return a.strip().lower() == b.strip().lower()
    return len(wa & wb) / len(wa | wb) >= DUPLICATE_OVERLAP


def caller_key(room: Any) -> str:
    """``<trunk id>/<number>`` of the SIP caller, or "" when either is missing.

    The trunk id is the inbound trunk the SIP server matched (its allowed addresses or auth), so a key names a
    number as presented by that trunk, not a number any caller could claim.
    """
    for participant in getattr(room, "remote_participants", {}).values():
        attributes = getattr(participant, "attributes", None) or {}
        trunk, number = attributes.get("sip.trunkID", ""), attributes.get("sip.phoneNumber", "")
        if trunk and number:
            return f"{trunk}/{number}"
    return ""


def allowed_callers(raw: str) -> set[str]:
    return {part.strip() for part in raw.split(",") if part.strip()}


def display_caller(key: str) -> str:
    """The key for a log line: an internal extension in full, a longer (phone) number masked to its last two."""
    if not key:
        return "-"
    trunk, _, number = key.partition("/")
    if len(number) <= 6:
        return key
    return f"{trunk}/…{number[-2:]}"


class MissedAnswers:
    """Late answers a caller never heard, per caller, for the next call. In memory: shared by the worker's calls."""

    def __init__(self, clock: Any = time.monotonic) -> None:
        self._clock = clock
        self._by_caller: dict[str, list[tuple[float, LateAnswer]]] = {}

    def keep(self, caller: str, item: LateAnswer) -> None:
        if not caller:
            return
        kept = self._by_caller.setdefault(caller, [])
        kept.append((self._clock(), item))
        del kept[:-MAX_MISSED_PER_CALLER]  # the newest few: a long backlog is not news anymore

    def take(self, caller: str, *, ttl_s: float) -> list[LateAnswer]:
        """The caller's missed answers younger than ``ttl_s``, removed from the store."""
        kept = self._by_caller.pop(caller, []) if caller else []
        now = self._clock()
        return [item for when, item in kept if now - when <= ttl_s]


_shared = MissedAnswers()


def shared_missed() -> MissedAnswers:
    return _shared
