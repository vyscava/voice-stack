"""Hosted batch STT through OpenRouter's /audio/transcriptions, with key terms.

livekit's openai.STT cannot send ``keyterms`` (a multipart field repeated once per term) and
some hosted models take them (elevenlabs/scribe-v2) while others refuse the request outright
(deepgram/nova-3: 400), so the field is sent only when terms are configured. Batch only: one
request per VAD segment, with FallbackBatchSTT in front of the local ASR as before.
"""

from __future__ import annotations

from typing import Any

import httpx
from livekit import rtc
from livekit.agents import APIConnectionError, APIStatusError, APITimeoutError, stt
from livekit.agents.types import NOT_GIVEN, APIConnectOptions, NotGivenOr
from livekit.agents.utils import AudioBuffer


def parse_keyterms(raw: str) -> list[str]:
    """``"Acme, Zephyr"`` -> ``["Acme", "Zephyr"]``; blanks dropped, order kept."""
    return [t.strip() for t in raw.split(",") if t.strip()]


class HostedSTT(stt.STT[Any]):
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        keyterms: list[str] | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(capabilities=stt.STTCapabilities(streaming=False, interim_results=False))
        self._url = base_url.rstrip("/") + "/audio/transcriptions"
        self._key = api_key
        self._model = model
        self._keyterms = list(keyterms or [])
        self._client = client or httpx.AsyncClient()

    @property
    def model(self) -> str:
        return self._model

    @property
    def provider(self) -> str:
        return "openrouter"

    def _scrub(self, text: str) -> str:
        return text.replace(self._key, "***")[:300] if self._key else text[:300]

    async def _recognize_impl(
        self, buffer: AudioBuffer, *, language: NotGivenOr[str] = NOT_GIVEN, conn_options: APIConnectOptions
    ) -> stt.SpeechEvent:
        if not buffer:
            raise APIConnectionError("hosted STT got no audio", retryable=False)
        wav = rtc.combine_audio_frames(buffer).to_wav_bytes()
        form: dict[str, Any] = {"model": self._model}
        if self._keyterms:
            form["keyterms"] = self._keyterms  # repeated once per term
        try:
            response = await self._client.post(
                self._url,
                headers={"Authorization": f"Bearer {self._key}"},
                data=form,
                files={"file": ("file.wav", wav, "audio/wav")},
                timeout=httpx.Timeout(conn_options.timeout),
            )
        except httpx.TimeoutException:
            raise APITimeoutError() from None
        except httpx.HTTPError as exc:
            raise APIConnectionError(self._scrub(f"hosted STT request failed: {type(exc).__name__}: {exc}")) from None
        if response.status_code >= 400:
            raise APIStatusError(
                self._scrub(f"hosted STT error {response.status_code}: {response.text}"),
                status_code=response.status_code,
            )
        try:
            text = str(response.json().get("text") or "")
        except (ValueError, AttributeError):
            raise APIConnectionError("hosted STT returned an unreadable response") from None
        return stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[stt.SpeechData(text=text, language="")],  # type: ignore[arg-type]
        )

    async def aclose(self) -> None:
        await self._client.aclose()
