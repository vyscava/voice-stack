"""A talking model: chat completions that answer with audio as well as text.

``AudioTurn`` streams one such request from OpenRouter and yields events: the
transcript of what the model says, its audio (PCM16, 24 kHz, mono), and any
tool call it makes. It is only the client. Turning events into a call (the
fallback to the text brain, the queue between LiveKit's nodes) is
audio_agent.py; the persona is audio_persona.py.

The one tool, ``ask_assistant``, hands a question to the regular brain, which
has the tools, memory and knowledge the talking model lacks.
"""

from __future__ import annotations

import base64
import json
import logging
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

import httpx

from core.settings import Settings
from voice_agent.brains import iter_sse, sse_lines

logger = logging.getLogger("voice_agent")

SAMPLE_RATE = 24000  # what the model sends: PCM16, mono
INNER_BRAINS = ("openai", "nats")
LOOPBACK_HOSTS = ("localhost", "127.0.0.1", "::1")

ASK_TOOL_NAME = "ask_assistant"
ASK_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": ASK_TOOL_NAME,
        "description": (
            "Ask the home assistant, the brain that has tools, memory and knowledge, about anything beyond small "
            "talk: the house, servers, calendar, tasks, or any fact you do not know. Pass the caller's question "
            "with the context it needs, as a question that stands on its own; when the caller means a specific "
            "person or agent, name them in it. Several questions can run at once."
        ),
        "parameters": {
            "type": "object",
            "properties": {"question": {"type": "string", "description": "What to ask, in the caller's words."}},
            "required": ["question"],
        },
    },
}


class AudioError(RuntimeError):
    """The audio request failed. The message never contains the API key."""

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status  # the HTTP status, when the server answered with an error

    @property
    def permanent(self) -> bool:
        """A client error that retrying cannot fix (a bad key, voice or model), not a timeout or rate limit."""
        return self.status is not None and 400 <= self.status < 500 and self.status not in (408, 429)


class ClipRejected(AudioError):
    """A rendered clip was not the line (the model answered it, or the length is off): not a service failure."""


@dataclass(frozen=True)
class Transcript:
    text: str


@dataclass(frozen=True)
class Pcm:
    data: bytes


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str


AudioEvent = Transcript | Pcm | ToolCall


class Base64Pcm:
    """Decode base64 that arrives in arbitrary pieces: only whole 4-character groups decode."""

    def __init__(self) -> None:
        self._rest = ""

    def feed(self, piece: str) -> bytes:
        buffered = self._rest + piece
        cut = len(buffered) // 4 * 4
        self._rest = buffered[cut:]
        return base64.b64decode(buffered[:cut], validate=True) if cut else b""


class AudioTurn:
    """One streaming audio-out chat completion per ``stream`` call."""

    def __init__(self, *, client: httpx.AsyncClient, api_key: str, base_url: str, model: str, voice: str) -> None:
        self._client = client
        self._key = api_key
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._model = model
        self._voice = voice

    def scrub(self, text: str) -> str:
        """``text`` with the API key (and any bearer header) removed, and shortened."""
        if self._key:
            text = text.replace(self._key, "***")
        return text.replace("Bearer ", "Bearer-")[:300]

    async def aclose(self) -> None:
        await self._client.aclose()

    async def stream(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None
    ) -> AsyncGenerator[AudioEvent, None]:
        body: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "modalities": ["text", "audio"],
            "audio": {"voice": self._voice, "format": "pcm16"},
            "stream": True,
        }
        if tools:
            body["tools"] = tools
        decoder = Base64Pcm()
        calls: dict[int, dict[str, str]] = {}
        try:
            headers = {"Authorization": f"Bearer {self._key}"}
            async with self._client.stream("POST", self._url, json=body, headers=headers) as response:
                if response.status_code >= 400:
                    detail = (await response.aread()).decode("utf-8", "replace")
                    raise AudioError(
                        self.scrub(f"audio request failed: HTTP {response.status_code}: {detail}"),
                        status=response.status_code,
                    )
                async for _, data in iter_sse(sse_lines(response.aiter_text())):
                    if data.strip() == "[DONE]":
                        break
                    for event in self._events(data, decoder, calls):
                        yield event
        except (httpx.HTTPError, httpx.StreamError, httpx.InvalidURL) as exc:
            raise AudioError(self.scrub(f"audio request failed: {type(exc).__name__}: {exc}")) from None
        for index in sorted(calls):  # the stream is closed: a call is complete only at its end
            call = calls[index]
            yield ToolCall(id=call["id"], name=call["name"], arguments=call["arguments"] or "{}")

    def _events(self, data: str, decoder: Base64Pcm, calls: dict[int, dict[str, str]]) -> list[AudioEvent]:
        try:
            obj = json.loads(data)
        except ValueError:
            logger.warning(f"audio stream: skipped an unreadable chunk: {self.scrub(data[:80])!r}")
            return []
        try:
            return self._parse(obj, decoder, calls)
        except AudioError:
            raise
        except (TypeError, ValueError, AttributeError, KeyError):
            raise AudioError("audio stream carried a malformed chunk") from None

    def _parse(self, obj: Any, decoder: Base64Pcm, calls: dict[int, dict[str, str]]) -> list[AudioEvent]:
        if not isinstance(obj, dict):
            return []
        if obj.get("error"):
            raise AudioError(self.scrub(f"audio stream error: {obj['error']}"))
        events: list[AudioEvent] = []
        for choice in obj.get("choices") or []:
            delta = choice.get("delta") or {}
            audio = delta.get("audio") or {}
            if audio.get("transcript"):
                events.append(Transcript(str(audio["transcript"])))
            if audio.get("data"):
                pcm = decoder.feed(str(audio["data"]))
                if pcm:
                    events.append(Pcm(pcm))
            if delta.get("content"):  # a text-only delta: the words, with no audio of their own
                events.append(Transcript(str(delta["content"])))
            for piece in delta.get("tool_calls") or []:
                call = calls.setdefault(int(piece.get("index", 0)), {"id": "", "name": "", "arguments": ""})
                fn = piece.get("function") or {}
                call["id"] = piece.get("id") or call["id"]
                call["name"] = fn.get("name") or call["name"]
                call["arguments"] += fn.get("arguments") or ""
        return events


def inner_settings(settings: Settings) -> Settings:
    """The settings the regular brain is built from: AGENT_BRAIN_INNER stands in for AGENT_BRAIN."""
    return settings.model_copy(update={"AGENT_BRAIN": settings.AGENT_BRAIN_INNER.strip().lower()})


def check_openrouter_url(settings: Settings) -> None:
    """The bearer key is sent to AGENT_OPENROUTER_BASE_URL: never in clear text over a network."""
    url = urlsplit(settings.AGENT_OPENROUTER_BASE_URL.strip())
    if url.scheme != "https" and not (url.scheme == "http" and url.hostname in LOOPBACK_HOSTS):
        raise ValueError("AGENT_OPENROUTER_BASE_URL must be https (http only for a loopback host)")


def check_audio_settings(settings: Settings) -> None:
    """Fail at worker start, not on the first call: a key is needed and the inner brain must be a real one."""
    if not settings.AGENT_OPENROUTER_API_KEY.get_secret_value().strip():
        raise ValueError("AGENT_BRAIN=audio needs AGENT_OPENROUTER_API_KEY")
    check_openrouter_url(settings)
    inner = settings.AGENT_BRAIN_INNER.strip().lower()
    if inner not in INNER_BRAINS:
        raise ValueError(f"unknown AGENT_BRAIN_INNER {settings.AGENT_BRAIN_INNER!r}: expected 'openai' or 'nats'")


def build_audio_turn(settings: Settings) -> AudioTurn:
    return AudioTurn(
        client=httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=5.0)),
        api_key=settings.AGENT_OPENROUTER_API_KEY.get_secret_value(),
        base_url=settings.AGENT_OPENROUTER_BASE_URL,
        model=settings.AGENT_AUDIO_MODEL,
        voice=settings.AGENT_AUDIO_VOICE,
    )
