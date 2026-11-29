"""The talking model's system prompt, written by the regular brain.

The regular brain already has a name and a personality. Rather than keep a second
copy that drifts, the brain is asked once to write the prompt a voice model
should use to speak as it, and that text is cached and refreshed on a timer.
Until it is ready (or if the brain cannot answer) a configured default is used.

The refresher runs on its own thread and event loop, started with the worker:
calls come and go, each on its own loop, but the persona belongs to the process.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time

from core.settings import Settings
from voice_agent.audio_brain import inner_settings
from voice_agent.brains import Brain, Turn, build_brain

logger = logging.getLogger("voice_agent")

PERSONA_REQUEST = (
    "Write a short system prompt (under 120 words) for a voice model that will speak as you on phone calls: "
    "your name, personality, and how you speak. Output only the prompt."
)
RULES = (
    "Rules: speak briefly, in short spoken sentences, in the language the caller uses. "
    "For anything factual about the home, servers, calendar or tasks, call ask_assistant and answer from its result; "
    "never guess. Never read tags, brackets or markup aloud. "
    "A user message that starts with [phone-system] is the context of an outbound call you placed, not something "
    "the caller said: follow it and greet them."
)
MAX_PERSONA_CHARS = 1200
RETRY_S = 60.0


class PersonaCache:
    def __init__(self, *, default: str, ttl_s: float) -> None:
        self._default = default.strip()
        self._ttl_s = ttl_s
        self._generated = ""
        self.refreshed_at = 0.0

    @property
    def ttl_s(self) -> float:
        return self._ttl_s

    def prompt(self) -> str:
        """The persona (generated once ready, else the default) with the fixed rules."""
        return f"{self._generated or self._default}\n\n{RULES}"

    async def refresh(self, brain: Brain, *, timeout_s: float) -> bool:
        """Ask ``brain`` for the persona. A failure keeps what is cached and returns False."""
        try:
            stream = brain.reply([Turn("user", PERSONA_REQUEST)], call_id="persona", turn_id=0, language=None)

            async def collect() -> str:
                return "".join([c async for c in stream if isinstance(c, str)])

            text = (await asyncio.wait_for(collect(), timeout=timeout_s)).strip()
        except Exception as exc:  # noqa: BLE001 - the default persona keeps working
            logger.warning(f"audio persona not refreshed: {type(exc).__name__}")
            return False
        if not text:
            logger.warning("audio persona not refreshed: the brain wrote nothing")
            return False
        self._generated = text[:MAX_PERSONA_CHARS]
        self.refreshed_at = time.monotonic()
        logger.info("audio persona refreshed from the brain")
        return True

    async def run(self, brain: Brain, *, timeout_s: float, retry_s: float = RETRY_S) -> None:
        """Refresh now and then every TTL (sooner after a failure), until cancelled."""
        while True:
            ok = await self.refresh(brain, timeout_s=timeout_s)
            await asyncio.sleep(self._ttl_s if ok else min(retry_s, self._ttl_s))


_lock = threading.Lock()
_shared: PersonaCache | None = None


def shared_persona(settings: Settings) -> PersonaCache:
    """The process's persona cache (one for every call)."""
    global _shared
    with _lock:
        if _shared is None:
            _shared = PersonaCache(default=settings.AGENT_AUDIO_PERSONA, ttl_s=settings.AGENT_AUDIO_PERSONA_TTL_S)
        return _shared


def start_persona_refresh(settings: Settings) -> threading.Thread:
    """Start the background refresh for AGENT_BRAIN=audio, on a thread with its own loop."""
    cache = shared_persona(settings)

    async def main() -> None:
        brain = build_brain(inner_settings(settings))
        try:
            await cache.run(brain, timeout_s=settings.AGENT_BRAIN_TIMEOUT_S)
        finally:
            await brain.aclose()

    thread = threading.Thread(target=lambda: asyncio.run(main()), name="voice-agent-persona", daemon=True)
    thread.start()
    return thread
