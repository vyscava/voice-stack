"""Bench hosted speech models through OpenRouter: time to first audio and to first text.

Measures, from wherever it runs (run it on the voice host, next to the agent):

* talking models (audio out from chat completions): time to the first audio
  chunk and to the first transcript text, and whether a tool call arrives in
  the same turn as audio (``--tools``);
* text-to-speech: time to the first audio byte of a streamed reply;
* speech-to-text: time to the full transcript of a short clip.

The API key is read from AGENT_OPENROUTER_API_KEY and never printed. The
easiest way to run it is inside the agent container, where the deploy puts
the key in the environment:

    docker exec -i voice-stack-agent python - --runs 3 < scripts/bench_audio.py

Results are printed as one JSON line per measurement, then a summary table.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import statistics
import struct
import sys
import time
import wave
from typing import Any

import httpx

# Overridable for a proxy; the bearer token goes wherever this points.
API = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
PROMPT = "In one short sentence, tell me what you can help me with today."
SPOKEN = "Hi, it's your assistant. The backup finished with two warnings. Do you want the details now?"

TALKING = ["openai/gpt-audio-mini", "openai/gpt-audio"]
TTS = [  # voice None: the first voice the model lists (GET /audio/speech/models)
    ("elevenlabs/eleven-flash-v2.5", None),
    ("elevenlabs/eleven-turbo-v2.5", None),
    ("deepgram/aura-2", None),
    ("google/gemini-3.8-flash-tts", None),
    ("hexgrad/kokoro-82m", None),
]
STT = ["deepgram/nova-3", "elevenlabs/scribe-v2", "openai/whisper-large-v3-turbo", "nvidia/parakeet-tdt-0.6b-v3"]

TOOL = {
    "type": "function",
    "function": {
        "name": "ask_assistant",
        "description": "Ask the home assistant a question about the house, its servers or the calendar.",
        "parameters": {
            "type": "object",
            "properties": {"question": {"type": "string"}},
            "required": ["question"],
        },
    },
}
TOOL_PROMPT = "Check with the home assistant whether the NAS backup finished, then tell me."


class StreamError(RuntimeError):
    """An error the API reported inside a 200 stream."""


def scrub(text: str, key: str) -> str:
    return text.replace(key, "***")[:200]


def default_voices(client: httpx.Client, key: str) -> dict[str, str]:
    """First listed voice per TTS model; empty when the listing is unavailable."""
    try:
        r = client.get(f"{API}/audio/speech/models", headers=headers(key))
        r.raise_for_status()
        models = r.json().get("data", [])
    except Exception:  # noqa: BLE001 - the bench goes on without defaults
        return {}
    voices: dict[str, str] = {}
    for m in models:
        for modality in m.get("output_modalities") or []:
            voice = ((modality or {}).get("supported_parameters") or {}).get("voice") or {}
            values = voice.get("values") if voice.get("type") == "enum" else None
            if values and isinstance(values[0], str):
                voices[m.get("id", "")] = values[0]
                break
    return voices


def headers(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}


def tone_wav(seconds: float = 1.5, rate: int = 16000) -> bytes:
    """A stand-in clip when no speech sample is given (STT accuracy is then meaningless)."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(
            b"".join(
                struct.pack("<h", int(8000 * math.sin(2 * math.pi * 220 * i / rate)))
                for i in range(int(seconds * rate))
            )
        )
    return buf.getvalue()


def talking(client: httpx.Client, key: str, model: str, *, tools: bool) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "modalities": ["text", "audio"],
        "audio": {"voice": "alloy", "format": "pcm16"},
        "stream": True,
        "messages": [{"role": "user", "content": TOOL_PROMPT if tools else PROMPT}],
    }
    if tools:
        body["tools"] = [TOOL]
    started = time.perf_counter()
    first_audio = first_text = None
    audio_b64_chars = 0
    tool_call = False
    audio_before_tool = False
    with client.stream("POST", f"{API}/chat/completions", headers=headers(key), json=body) as r:
        if r.status_code != 200:
            return {"error": r.status_code, "detail": scrub(r.read().decode(errors="replace"), key)}
        for line in r.iter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            if chunk.get("error"):
                raise StreamError(scrub(json.dumps(chunk["error"]), key))
            delta = (chunk.get("choices") or [{}])[0].get("delta") or {}
            audio = delta.get("audio") or {}
            now = time.perf_counter() - started
            if audio.get("data"):
                # Chunks need not be 4-character aligned: count, decode nothing.
                audio_b64_chars += len(audio["data"])
                if first_audio is None:
                    first_audio = now
            if (audio.get("transcript") or delta.get("content")) and first_text is None:
                first_text = now
            if delta.get("tool_calls"):
                tool_call = True
                audio_before_tool = audio_before_tool or first_audio is not None
    if first_audio is None and not tool_call:
        raise StreamError("the reply carried no audio")
    return {
        "first_audio_s": first_audio,
        "first_text_s": first_text,
        "total_s": time.perf_counter() - started,
        "audio_s": audio_b64_chars * 3 / 4 / 2 / 24000,
        "tool_call": tool_call,
        "audio_before_tool": audio_before_tool,
    }


def tts(client: httpx.Client, key: str, model: str, voice: str | None) -> dict[str, Any]:
    body: dict[str, Any] = {"model": model, "input": SPOKEN, "response_format": "pcm"}
    if voice:
        body["voice"] = voice
    started = time.perf_counter()
    first = None
    size = 0
    with client.stream("POST", f"{API}/audio/speech", headers=headers(key), json=body) as r:
        if r.status_code != 200:
            return {"error": r.status_code, "detail": scrub(r.read().decode(errors="replace"), key)}
        for chunk in r.iter_bytes():
            if chunk and first is None:
                first = time.perf_counter() - started
            size += len(chunk)
    return {"first_audio_s": first, "total_s": time.perf_counter() - started, "bytes": size}


def stt(client: httpx.Client, key: str, model: str, clip: bytes) -> dict[str, Any]:
    started = time.perf_counter()
    r = client.post(
        f"{API}/audio/transcriptions",
        headers={"Authorization": f"Bearer {key}"},
        data={"model": model},
        files={"file": ("clip.wav", clip, "audio/wav")},
    )
    elapsed = time.perf_counter() - started
    if r.status_code != 200:
        return {"error": r.status_code, "detail": scrub(r.text, key)}
    return {"total_s": elapsed, "text": (r.json().get("text") or "")[:120]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--only", choices=["talking", "tts", "stt"], action="append")
    ap.add_argument("--clip", help="a short speech WAV for the STT runs (default: a tone)")
    args = ap.parse_args()
    key = os.environ.get("AGENT_OPENROUTER_API_KEY", "").strip()
    if not key:
        print("AGENT_OPENROUTER_API_KEY is not set", file=sys.stderr)
        return 2
    only = set(args.only or ["talking", "tts", "stt"])
    clip = open(args.clip, "rb").read() if args.clip else tone_wav()
    rows: list[tuple[str, str, dict[str, Any]]] = []

    def measure(kind: str, model: str, call: Any, *call_args: Any, **call_kwargs: Any) -> None:
        # One model's failure never stops the run; each row prints as soon as it is measured.
        try:
            result = call(*call_args, **call_kwargs)
        except Exception as exc:  # noqa: BLE001 - recorded, not raised
            result = {"error": type(exc).__name__, "detail": scrub(str(exc), key)}
        rows.append((kind, model, result))
        print(json.dumps({"kind": kind, "model": model, **result}), flush=True)

    with httpx.Client(timeout=60) as client:
        voices = default_voices(client, key)
        if not voices:
            print("no voice listing: TTS models that need a voice will fail", file=sys.stderr)
        # Untimed warm-up so the first measured request does not pay TCP and TLS setup.
        try:
            client.get(f"{API}/models", headers=headers(key))
        except Exception:  # noqa: BLE001
            pass
        for _run in range(args.runs):
            if "talking" in only:
                for model in TALKING:
                    measure("talking", model, talking, client, key, model, tools=False)
                    measure("talking+tool", model, talking, client, key, model, tools=True)
            if "tts" in only:
                for model, voice in TTS:
                    measure("tts", model, tts, client, key, model, voice or voices.get(model))
            if "stt" in only:
                for model in STT:
                    measure("stt", model, stt, client, key, model, clip)
    print()
    print(f"{'kind':<13} {'model':<36} {'first audio (median)':>21} {'total (median)':>15} {'errors':>7}")
    for kind, model in dict.fromkeys((k, m) for k, m, _ in rows):
        results = [r for k, m, r in rows if (k, m) == (kind, model)]
        ok = [r for r in results if "error" not in r]
        fa = [r["first_audio_s"] for r in ok if r.get("first_audio_s") is not None]
        tot = [r["total_s"] for r in ok]
        med = lambda xs: f"{statistics.median(xs):.2f}s" if xs else "-"  # noqa: E731
        print(f"{kind:<13} {model:<36} {med(fa):>21} {med(tot):>15} {len(results) - len(ok):>7}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
