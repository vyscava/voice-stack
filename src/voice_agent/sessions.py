"""Which brain session a call talks to.

By default every call is its own session (the call id). A **verified** caller instead keeps one
session across calls, so a server that stores conversations by a session id (AGENT_LLM_SESSION_HEADER)
continues where the last call left off. That session ends:

* after AGENT_SESSION_TTL_S without use (``ttl``),
* after AGENT_SESSION_MAX_REQUESTS turns that asked the brain (``length``, said aloud: a long session is slower and
  gets summarised by the server, so the caller should know a new one began),
* when the caller says one of AGENT_SESSION_RESET_PHRASES (``spoken``).

Each end is one ``session_reset`` log line and a count in ``voice_agent_session_resets_total``.

**Verified** means someone other than the caller vouched for it: a ``voice.caller`` participant
attribute, which only this app's /token writes and only for a request carrying AGENT_CALLER_TOKEN,
or a SIP trunk and number listed in AGENT_AUDIO_MISSED_CALLERS. Anyone else gets a session per call.

Only the brain remembers. In AGENT_BRAIN=audio the talking model starts every call blank and learns
of earlier calls only by asking the brain.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import threading
import time
from collections.abc import Callable
from typing import Any

from livekit import rtc

from core.settings import Settings
from voice_agent import metrics
from voice_agent.audio_late import allowed_callers, caller_key

logger = logging.getLogger("voice_agent")

CALLER_ATTRIBUTE = "voice.caller"
CALLER_NAME_RE = re.compile(r"[A-Za-z0-9._+-]{1,64}")
ASSERTED = "assert/"
_SKIPPABLE = frozenset({"ok", "okay", "hey", "please", "now"})


def asserted_caller(room: Any) -> str:
    """The caller named by a token of ours, or ""."""
    for participant in getattr(room, "remote_participants", {}).values():
        # Only a token of ours can put the attribute on a WebRTC participant. A SIP
        # participant's attributes can come from the caller's own headers.
        if getattr(participant, "kind", None) != rtc.ParticipantKind.PARTICIPANT_KIND_STANDARD:
            continue
        name = (getattr(participant, "attributes", None) or {}).get(CALLER_ATTRIBUTE, "")
        if CALLER_NAME_RE.fullmatch(name):
            return f"{ASSERTED}{name}"
    return ""


def verified_caller(room: Any, settings: Settings) -> str:
    """The caller's key, or "" when nothing but the caller's own say-so identifies them."""
    asserted = asserted_caller(room)
    if asserted:
        return asserted
    key = caller_key(room)
    return key if key and key in allowed_callers(settings.AGENT_AUDIO_MISSED_CALLERS) else ""


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


def is_reset_phrase(said: str, phrases: str, *, name: str = "") -> bool:
    """Whether the whole utterance is a reset phrase, give or take "ok", "please" or the assistant's name.

    The whole utterance on purpose: "don't clear the session" must not clear it.
    """
    skip = _SKIPPABLE | set(_words(name))
    words = _words(said)
    while words and words[0] in skip:
        words = words[1:]
    while words and words[-1] in skip:
        words = words[:-1]
    return bool(words) and any(words == _words(p) for p in phrases.split("|"))


class CallerSessions:
    """The current session of each verified caller, shared by the worker's calls (they are threads).

    Callers are stored as a keyed hash, so neither the state file nor the session id holds a number.
    With ``path`` the state survives a restart.
    """

    def __init__(
        self, *, secret: str, ttl_s: float, max_requests: int, path: str = "", clock: Callable[[], float] = time.time
    ) -> None:
        self._secret = secret.encode()
        self._ttl_s = ttl_s
        self._max_requests = max_requests
        self._path = path
        self._clock = clock  # wall time: it is compared across restarts
        self._lock = threading.Lock()
        self._unsaved = False  # warn once: it is tried on every request
        self._by_caller: dict[str, dict[str, Any]] = self._load()

    def open(self, caller: str, *, cap: bool = True) -> tuple[str, str | None]:
        """The caller's session id for a request now, and why it replaced an earlier one (or None).

        ``cap`` False leaves a full session in place: it is replaced between turns, never inside one.
        """
        who = self._hash(caller)
        with self._lock:
            now = self._clock()
            entry = self._by_caller.get(who)
            rolled = None
            if entry is not None and now - entry["used"] > self._ttl_s:
                rolled = "ttl"
            elif entry is not None and cap and 0 < self._max_requests <= entry["requests"]:
                rolled = "length"
            if entry is None or rolled:
                entry = self._new(who)
            entry["used"] = now
            self._save()
            return entry["id"], rolled

    def reset(self, caller: str) -> str:
        who = self._hash(caller)
        with self._lock:
            entry = self._new(who)
            self._save()
            return str(entry["id"])

    def count(self, session_id: str) -> None:
        """One turn asked something of this session."""
        # A count, not tokens: servers report usage summed over a turn's tool loop, which says
        # what the turn cost and nothing about how large the session has grown.
        with self._lock:
            for entry in self._by_caller.values():
                if entry["id"] == session_id:
                    entry["requests"] += 1
                    self._save()

    def _hash(self, caller: str) -> str:
        return hmac.new(self._secret, caller.encode(), hashlib.sha256).hexdigest()[:16]

    def _new(self, who: str) -> dict[str, Any]:
        entry = {"id": f"caller-{who}-{secrets.token_hex(4)}", "used": self._clock(), "requests": 0}
        self._by_caller[who] = entry
        return entry

    def _load(self) -> dict[str, dict[str, Any]]:
        if not self._path:
            return {}
        try:
            with open(self._path, encoding="utf-8") as handle:
                data = json.load(handle)
            return {
                str(who): {"id": str(e["id"]), "used": float(e["used"]), "requests": int(e["requests"])}
                for who, e in data.items()
            }
        except FileNotFoundError:
            return {}
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            logger.warning(f"session state unreadable ({type(exc).__name__}): starting over")
            return {}

    def _save(self) -> None:
        if not self._path:
            return
        temp = f"{self._path}.tmp"
        try:
            with open(os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as handle:
                json.dump(self._by_caller, handle)
            os.replace(temp, self._path)
        except OSError as exc:  # the call goes on; only a restart would forget
            if not self._unsaved:
                logger.warning(f"session state not saved: {type(exc).__name__}")
            self._unsaved = True


class CallSession:
    """One call's view of it. ``resolve`` returns the verified caller, "" until (or unless) there is one."""

    def __init__(self, call_id: str, store: CallerSessions | None, resolve: Callable[[], str]) -> None:
        self._call_id = call_id
        self._store = store
        self._resolve = resolve
        self._caller = ""
        self._resets = 0
        self._notice = False
        self._unasked = True  # this turn has not asked the brain anything yet

    def key(self, *, cap: bool = False) -> str:
        """The session id for a request made now."""
        caller = self._verified()
        if self._store is None or not caller:
            # Cut first: the id sent to a brain is shortened, which would drop the suffix.
            return f"{self._call_id[:56]}-r{self._resets}" if self._resets else self._call_id
        session_id, rolled = self._store.open(caller, cap=cap)
        if rolled:
            self._record(rolled)
            self._notice = self._notice or rolled == "length"
        return session_id

    def reset(self) -> None:
        """The caller asked for a new session."""
        caller = self._verified()
        if self._store is not None and caller:
            self._store.reset(caller)
        else:
            self._resets += 1
        self._record("spoken")

    def take_notice(self) -> bool:
        """Whether the caller is still to be told that the session was replaced under them."""
        notice, self._notice = self._notice, False
        return notice

    def turn(self) -> None:
        """The caller finished speaking: a session that ran out is replaced now, before anything is asked."""
        self.key(cap=True)
        self._unasked = True

    def request(self) -> str:
        """The session id for a request to the brain. A turn counts once, however many it makes."""
        session_id = self.key(cap=self._unasked)
        if self._unasked and self._store is not None:
            self._store.count(session_id)
        self._unasked = False
        return session_id

    def _verified(self) -> str:
        self._caller = self._caller or self._resolve()
        return self._caller

    def _record(self, reason: str) -> None:
        metrics.SESSION_RESETS.labels(reason=reason).inc()
        logger.info(f"session_reset call_id={self._call_id} reason={reason}")


_shared: CallerSessions | None = None
_shared_lock = threading.Lock()


def shared_sessions(settings: Settings) -> CallerSessions | None:
    """The worker's one store, or None when sessions are per call.

    Per call when AGENT_SESSION_TTL_S is 0, and for any brain but ``openai`` with a session header:
    without one the call itself holds the history, and a NATS peer is told its conversation is the call.
    """
    global _shared
    if settings.AGENT_SESSION_TTL_S <= 0 or settings.AGENT_BRAIN.strip().lower() != "openai":
        return None
    if not settings.AGENT_LLM_SESSION_HEADER.strip():
        return None
    if not settings.LIVEKIT_API_SECRET:
        return None
    with _shared_lock:
        if _shared is None:
            _shared = CallerSessions(
                secret=settings.LIVEKIT_API_SECRET,
                ttl_s=settings.AGENT_SESSION_TTL_S,
                max_requests=settings.AGENT_SESSION_MAX_REQUESTS,
                path=settings.AGENT_SESSION_STATE_FILE,
            )
        return _shared


def call_session(
    settings: Settings, brain_settings: Settings, call_id: str, room: Any, *, outbound: bool
) -> CallSession:
    """The session of one call. Never a lasting one on a call OUT: whoever answers is not known to be the caller."""
    return CallSession(
        call_id, shared_sessions(brain_settings), lambda: "" if outbound else verified_caller(room, settings)
    )
