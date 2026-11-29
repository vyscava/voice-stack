"""Fakes for the audio brain tests: a scripted AudioTurn and a mock OpenRouter SSE stream."""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import httpx

from voice_agent.audio_brain import AudioError, AudioTurn

KEY = "sk-or-secret-key-123"


def chat_ctx(*pairs: tuple[str, str]) -> Any:
    return SimpleNamespace(items=[SimpleNamespace(role=r, text_content=t) for r, t in pairs])


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def delta(**fields: Any) -> dict[str, Any]:
    return {"choices": [{"delta": fields}]}


def sse(*objs: Any, done: bool = True) -> bytes:
    body = b"".join(b"data: " + json.dumps(o).encode() + b"\n\n" for o in objs)
    return body + (b"data: [DONE]\n\n" if done else b"")


class Pieces(httpx.AsyncByteStream):
    """A response body in the given pieces; ``hang`` keeps it open after them. Records being closed."""

    def __init__(self, *pieces: bytes, hang: bool = False) -> None:
        self.pieces, self.hang, self.closed = pieces, hang, False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for piece in self.pieces:
            yield piece
        if self.hang:
            await asyncio.Event().wait()

    async def aclose(self) -> None:
        self.closed = True


def audio_turn(handler: Any) -> AudioTurn:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return AudioTurn(client=client, api_key=KEY, base_url="https://or.example/api/v1", model="m", voice="alloy")


class FakeAudio:
    """``stream`` plays one script per request: events, an exception to raise, or a float to sleep."""

    def __init__(self, *scripts: list[Any]) -> None:
        self.scripts = list(scripts)
        self.requests: list[tuple[list[dict[str, Any]], Any]] = []
        self.closed = False

    async def stream(self, messages: list[dict[str, Any]], tools: Any = None) -> AsyncIterator[Any]:
        self.requests.append((json.loads(json.dumps(messages)), tools))
        for step in self.scripts.pop(0):
            if isinstance(step, float):
                await asyncio.sleep(step)
            elif isinstance(step, Exception):
                raise step
            else:
                yield step

    async def aclose(self) -> None:
        self.closed = True


def failing(msg: str = "boom") -> list[Any]:
    return [AudioError(msg)]
