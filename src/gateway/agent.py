"""Reaching an agent over NATS, and getting an answer back.

Two ways an answer comes back
-----------------------------
``publish`` reports success even when the server asynchronously rejects the
message on an ACL violation, so nothing here treats a send as success: only an
answer does, and silence becomes a timeout.

The message is published with a reply inbox, which a peer that speaks NATS
request/reply answers directly. A peer that cannot (its framework does not hand
the reply subject to the model) publishes a DM back instead, citing our
``msg_id`` as ``in_reply_to`` or our ``ask_id``: on
``agents.<peer>.dm.<self>.reply``, or on ``...<self>.ask`` when it answers on
the topic it was asked on. All are awaited at once. Only the peer may publish on
those subjects, and a DM that cites neither id is not an answer. This happens
only with topic ``ask``, which is what makes a peer cite the ids.

Subject grammar
---------------
An agent may publish only under its own prefix, so a DM from us to a peer is::

    agents.<self>.dm.<peer>.<topic>

read as *from* dot dm dot *to*. Getting this backwards is not an error you see:
the server rejects it asynchronously and the publish still reports success. That
is why ``self_name`` must match the bus identity exactly, with no shortening.

Text only
---------
``ask`` takes and returns ``str``. Audio is produced and consumed on the same
host and never crosses the bus: NATS has a ~1 MB default payload and is a
message bus rather than a media pipe, and raw household audio should not exist
as a routable message.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
import uuid
from typing import Any
from urllib.parse import urlsplit

from core.logging import logger_gateway as logger
from gateway import metrics
from gateway.redact import _LIST_SPLIT_RE, redact_url, scrub_urls


def nats_tls_kwargs(servers: str) -> dict[str, Any]:
    """Extra ``nats.connect`` options for a ``tls://`` URL, none for ``nats://``.

    nats-py upgrades an INFO-first connection only when the server says
    ``tls_required``. Under a server-side ``allow_non_tls`` setting it does not, so a
    ``tls://`` URL alone stays plaintext and still sends the password in clear.
    Handshake-first is the option that gives real TLS in that window. A
    ``nats://`` URL keeps today's behaviour exactly.
    """
    if servers.lower().startswith("tls://"):
        return {"tls_handshake_first": True}
    return {}


def nats_url_user(servers: str) -> str:
    """The NATS user nats-py will authenticate as for ``servers``, or ``""``.

    Read from the first server's ``user:password@`` userinfo, the way nats-py
    reads it. A lone userinfo (``nats://x@host``) is an auth TOKEN to nats-py,
    not a user, so it yields ``""``: a token must never end up in a subject.
    """
    first = _LIST_SPLIT_RE.split(str(servers))[0].strip()
    if not first:
        return ""
    if "://" not in first:
        first = f"nats://{first}"
    try:
        parts = urlsplit(first)
        user, password = parts.username, parts.password
    except ValueError:
        return ""
    if not user or password is None:
        return ""
    return user


def nats_inbox_kwargs(servers: str, inbox_prefix: str = "") -> dict[str, Any]:
    """``nats.connect`` option that puts our inboxes under ``_INBOX.<user>``.

    A server may narrow each user's subscribe grant from
    ``_INBOX.>`` to ``_INBOX.<user>.>``, so a request/reply inbox outside that
    prefix would never receive its reply. ``inbox_prefix`` set explicitly wins;
    otherwise the prefix is derived from the user in the URL, so prefix and
    credentials cannot drift. Never from ``self_name``: the bus identity in the
    subject and the NATS user are different things. No user, no option.

    nats-py appends the ``.`` separator itself, so a trailing dot is dropped
    (``_INBOX.u.`` would yield ``_INBOX.u..<nuid>``, outside the grant).
    """
    prefix = inbox_prefix.strip().rstrip(".")
    if not prefix:
        user = nats_url_user(servers)
        if not user:
            return {}
        prefix = f"_INBOX.{user}"
    return {"inbox_prefix": prefix}


class NatsAgent:
    """Asks a peer agent a question and waits for its reply."""

    def __init__(
        self,
        *,
        servers: str,
        self_name: str,
        peer: str,
        topic: str = "voice",
        connect_timeout_s: float = 2.0,
        max_reconnect_attempts: int = 3,
        inbox_prefix: str = "",
    ) -> None:
        self._servers = servers
        self._self_name = self_name
        self._peer = peer
        self._topic = topic
        self._connect_timeout_s = connect_timeout_s
        self._max_reconnect_attempts = max_reconnect_attempts
        self._inbox_prefix = inbox_prefix
        self._nc: Any = None
        self._lock = asyncio.Lock()

    @property
    def subject(self) -> str:
        return f"agents.{self._self_name}.dm.{self._peer}.{self._topic}"

    @property
    def answer_subjects(self) -> tuple[str, ...]:
        """Where the peer publishes a DM back to us. Empty unless we asked on "ask"."""
        if self._topic != "ask":
            return ()
        prefix = f"agents.{self._peer}.dm.{self._self_name}"
        return (f"{prefix}.reply", f"{prefix}.ask")

    async def connect(self) -> None:
        """Connect once and reuse. Safe to call repeatedly.

        Fails FAST rather than retrying: the caller turns a dead bus into
        speech, and a client quietly reconnecting for a minute would defeat
        that by making the exchange hang instead.
        """
        async with self._lock:
            if self._nc is not None and self._nc.is_connected:
                return
            import nats

            self._nc = await nats.connect(
                self._servers,
                connect_timeout=self._connect_timeout_s,
                allow_reconnect=True,
                max_reconnect_attempts=self._max_reconnect_attempts,
                **nats_tls_kwargs(self._servers),
                **nats_inbox_kwargs(self._servers, self._inbox_prefix),
            )
            logger.info(f"NATS connected: {redact_url(self._servers)}, publishing on {self.subject}")

    async def close(self) -> None:
        if self._nc is not None:
            try:
                await self._nc.drain()
            except Exception as exc:
                logger.debug(f"NATS drain skipped: {scrub_urls(exc)}")
            self._nc = None

    async def ask(self, text: str, *, timeout_s: float, meta: dict[str, str | int] | None = None) -> str:
        """Send `text` to the peer and return its reply.

        Raises TimeoutError if the peer does not answer in time. The caller
        turns that into speech rather than a hang.

        ``meta`` adds per-turn context (e.g. a call id and turn number, so a
        peer can keep one conversation per call). It can never replace the
        fields below: what was heard, and where it came from, stay authoritative.
        """
        # `text` carries the transcript, and `source` says where it came from.
        #
        # Without the marker an ASR transcript is indistinguishable from typed
        # input, so a peer treats a MISHEARING as a genuine question and answers
        # it confidently -- and the gateway then speaks that answer aloud in a
        # human voice, which is a far more convincing way to be wrong than text.
        # Told the input was heard rather than read, a peer can say "I heard X"
        # when X looks implausible. Asked for by a peer agent, which is on
        # the receiving end of exactly this failure.
        # `text` is the cleaned form a peer should ACT on. `transcript` is what
        # ASR actually returned, verbatim, and must never be rewritten.
        #
        # They are equal today apart from whitespace, which prompted a fair
        # question from a peer agent: is `transcript` load-bearing or
        # documentation? Answer: it is the RAW channel, and it earns its keep
        # the moment anything sits between ASR and the DM -- a normaliser, a
        # spell-corrector, or a fast model rewriting the query in the two-brain
        # shape. At that point a peer needs to see what was HEARD, not what was
        # tidied, in order to say "I heard X" about a mishearing.
        #
        # So: whatever is added between here and ASR, `transcript` stays raw.
        # Collapsing these into one field would quietly remove that guarantee.
        msg_id, ask_id = f"vg-{uuid.uuid4().hex}", f"vg-{uuid.uuid4().hex}"
        body: dict[str, object] = dict(meta or {})
        body.update(
            {
                "v": 1,
                "type": "dm",
                "id": msg_id,
                "msg_id": msg_id,
                "ask_id": ask_id,
                "text": text.strip(),
                "transcript": text,
                "source": "asr",
                "from": self._self_name,
                "to": self._peer,
            }
        )
        payload = json.dumps(body).encode()

        async def _connect_and_request() -> bytes:
            await self.connect()
            return await self._publish_and_wait(payload, msg_id, ask_id)

        # The CONNECT is inside the bound, not just the request. A client that
        # is busy reconnecting to a dead server would otherwise hang the
        # exchange for as long as it kept trying, and the caller would hear
        # nothing at all -- the one outcome this gateway must never produce.
        # Timed HERE rather than in the endpoint, because this is the only place
        # that knows where the agent call starts and stops. The agent is the
        # dominant term in an exchange -- measured at 19-20 s for a trivial
        # question against ~4 s for ASR and ~4 s for TTS -- so without this the
        # histograms cannot tell you WHERE the time went.
        started = time.monotonic()
        try:
            data = await asyncio.wait_for(_connect_and_request(), timeout=timeout_s)
        except asyncio.TimeoutError as exc:
            metrics.AGENT_DURATION.observe(time.monotonic() - started)
            raise TimeoutError(f"agent '{self._peer}' did not reply within {timeout_s}s") from exc
        metrics.AGENT_DURATION.observe(time.monotonic() - started)

        return _extract_reply(data)

    async def _publish_and_wait(self, payload: bytes, msg_id: str, ask_id: str) -> bytes:
        """Publish and return the first frame that answers it. The caller bounds the wait."""
        frames: asyncio.Queue[tuple[bool, Any]] = asyncio.Queue()

        async def _on_inbox(msg: Any) -> None:
            frames.put_nowait((False, msg))

        async def _on_dm(msg: Any) -> None:
            frames.put_nowait((True, msg))

        inbox = self._nc.new_inbox()
        subscriptions = []
        try:
            # Subscribed before publishing, on the same connection: the server
            # processes them in order, so a fast answer cannot be missed.
            subscriptions.append(await self._nc.subscribe(inbox, cb=_on_inbox))
            for subject in self.answer_subjects:
                # One at a time: each must be on the list the moment it exists.
                subscriptions.append(await self._nc.subscribe(subject, cb=_on_dm))  # noqa: PERF401
            await self._nc.publish(self.subject, payload, reply=inbox)
            while True:
                by_dm, msg = await frames.get()
                answer = _answer(msg, by_dm=by_dm, msg_id=msg_id, ask_id=ask_id)
                if answer is not None:
                    return answer
        finally:
            # Shielded: a second cancellation must not leave a subscription behind.
            await asyncio.shield(_release(subscriptions))


async def _release(subscriptions: list[Any]) -> None:
    for subscription in subscriptions:
        # Best effort: the connection may already be gone.
        with contextlib.suppress(Exception):
            await subscription.unsubscribe()


def _answer(msg: Any, *, by_dm: bool, msg_id: str, ask_id: str) -> bytes | None:
    """The frame's bytes if it answers our question, None to keep waiting."""
    if not by_dm and (msg.headers or {}).get("Status") == "503":
        raise RuntimeError("nobody is listening on the agent subject")
    try:
        body = json.loads(msg.data)
    except (ValueError, UnicodeDecodeError):
        body = None
    if not isinstance(body, dict):
        body = None
    if by_dm:
        if body is None or (body.get("in_reply_to") != msg_id and body.get("ask_id") != ask_id):
            return None
    elif body is not None and {"stream", "seq"} <= body.keys() and "text" not in body:
        return None  # a stream's acknowledgement, not the peer
    status = body.get("status") if body is not None else None
    if status in ("working", "blocked"):
        return None
    text = body.get("text") if body is not None else None
    # A peer that cannot send its answer sends this notice in its place.
    withheld = by_dm and isinstance(text, str) and text.startswith("[reply withheld by ")
    if status == "failed" or withheld:
        raise RuntimeError("the agent reported that it could not answer")
    return msg.data


def _extract_reply(raw: bytes) -> str:
    """Read the peer's reply, whether it answered with an envelope or bare text.

    Peers differ: some reply with the standard DM envelope as JSON, some with a
    plain string. Accepting both here is cheaper than requiring every agent in
    the fleet to change, and a reply we cannot parse is treated as empty so the
    caller speaks an error instead of reading JSON aloud.
    """
    try:
        decoded = raw.decode("utf-8")
    except UnicodeDecodeError:
        logger.warning("agent reply was not valid UTF-8")
        return ""

    stripped = decoded.strip()
    if not stripped.startswith("{"):
        return decoded

    try:
        body = json.loads(stripped)
    except json.JSONDecodeError:
        return decoded

    if not isinstance(body, dict):
        return decoded

    for key in ("text", "reply", "message", "body"):
        value = body.get(key)
        if isinstance(value, str) and value.strip():
            return value

    logger.warning(f"agent reply JSON had no text field; keys were {sorted(body)}")
    return ""
