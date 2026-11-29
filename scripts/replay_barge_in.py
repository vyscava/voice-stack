"""Replay recorded or synthetic audio through VAD + STT to measure false barge-ins.

While the agent talks, LiveKit interrupts it when the VAD reports speech lasting
at least ``min_duration`` seconds and, with ``min_words`` > 0, the transcript so
far holds at least ``min_words`` words. Noise (a door, dishes) and background
speech (a TV, another person) can trip that. This tool runs a set of clips
through the same Silero VAD the agent uses, transcribes each speech segment, and
replays a grid of gate settings (see ``voice_agent.barge_in``) to show, per
setting, how often a clip that must NOT interrupt does, and how many clips that
MUST interrupt are missed.

VAD runs through the LiveKit Silero plugin's public stream API (``silero.VAD.load()``
then ``vad.stream()``), fed 20 ms ``rtc.AudioFrame`` objects, with the plugin's
default options, which is what the agent loads. Reading START_OF_SPEECH and
END_OF_SPEECH events is simple offline and keeps the thresholds and hysteresis
identical to production, so the ONNX model is not driven directly.

This script is not shipped in the image. Run it where the speech services are
reachable, e.g. on the host that runs them, from the repo root::

    # 1. generate a synthetic set (needs the TTS service), then replay it
    python scripts/replay_barge_in.py --synth /tmp/barge \\
        --caller-voice VOICE_A --distractor-voice VOICE_B --out results.json

    # 2. replay your own recordings
    python scripts/replay_barge_in.py --manifest clips.json --out results.json

    # optional noise filter first (Linux only, needs the DeepFilterNet LADSPA library)
    python scripts/replay_barge_in.py --manifest clips.json --denoise-lib /path/libdeep_filter_ladspa.so

A manifest is a JSON list of ``{"path": "a.wav", "expect_interrupt": false, "label": "tv"}``;
relative paths resolve against the manifest's directory. A clip that fails is
recorded with its error and left out of the scores; the run continues.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import sys
import wave
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from voice_agent.barge_in import GateConfig, Segment, score  # noqa: E402

VAD_RATE = 16000
DENOISE_RATE = 48000
FRAME_S = 0.02  # VAD input frame
TAIL_S = 1.0  # silence appended so a clip that ends mid-speech still closes its segment
ASR_PAD_S = 0.1  # audio kept around a segment when cutting it for STT

CALLER_RMS = 0.1
ROOM_RMS = 0.004
TV_DB = -12.0
TV_CUTOFF_HZ = 4000.0

CALLER_PHRASES = ["wait, stop", "hold on, I have a question", "no, that's wrong"]
TV_SENTENCES = [
    "Officials said on Tuesday that the new bridge will open to traffic early next year.",
    "Stocks closed higher as investors weighed fresh data on inflation and hiring.",
    "A strong storm is expected to move across the coast overnight, bringing heavy rain.",
    "The city council voted to extend the hours of the public library on weekends.",
    "Scientists reported a new method for recycling batteries at a much lower cost.",
]


# ---------------------------------------------------------------- audio helpers


def decode_wav(data: bytes) -> tuple[np.ndarray, int]:
    """PCM WAV bytes to (mono float32 in [-1, 1], sample rate)."""
    with wave.open(io.BytesIO(data), "rb") as w:
        rate, channels, width, frames = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(frames)
    if width == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    elif width == 1:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"unsupported WAV sample width: {width} bytes")
    if channels > 1:
        x = x[: len(x) // channels * channels].reshape(-1, channels).mean(axis=1)
    return x.astype(np.float32), rate


def encode_wav(samples: np.ndarray, rate: int) -> bytes:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def resample(x: np.ndarray, src: int, dst: int) -> np.ndarray:
    """Linear-interpolation resample; the output has round(len * dst / src) samples."""
    if src == dst or len(x) == 0:
        return x.astype(np.float32, copy=True)
    n = int(round(len(x) * dst / src))
    positions = np.arange(n) * (src / dst)
    return np.interp(positions, np.arange(len(x)), x).astype(np.float32)


def denoise(x16: np.ndarray, library: str, attenuation_limit_db: float = 100.0) -> np.ndarray:
    """Run the agent's noise filter (48 kHz) over a 16 kHz signal."""
    from voice_agent.denoise import HOP, DeepFilter, HopBuffer

    x48 = resample(x16, VAD_RATE, DENOISE_RATE)
    filt = DeepFilter(library, attenuation_limit_db=attenuation_limit_db)
    try:
        buf = HopBuffer(filt.process)
        out = np.concatenate([buf.feed(x48[i : i + HOP]) for i in range(0, len(x48), HOP)])
    finally:
        filt.close()
    return resample(out[: len(x48)], DENOISE_RATE, VAD_RATE)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else 0.0


def scale_to_rms(x: np.ndarray, target: float) -> np.ndarray:
    r = rms(x)
    return x * (target / r) if r > 0 else x.copy()


def lowpass(x: np.ndarray, rate: int, cutoff_hz: float) -> np.ndarray:
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(len(x), 1.0 / rate)
    spec[freqs > cutoff_hz] = 0.0
    return np.fft.irfft(spec, n=len(x)).astype(np.float32)


def highpass(x: np.ndarray, rate: int, cutoff_hz: float) -> np.ndarray:
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(len(x), 1.0 / rate)
    spec[freqs < cutoff_hz] = 0.0
    return np.fft.irfft(spec, n=len(x)).astype(np.float32)


def room_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    return scale_to_rms(lowpass(rng.standard_normal(n).astype(np.float32), VAD_RATE, 2000.0), ROOM_RMS)


# ------------------------------------------------------------ synthetic transients

TRANSIENT_SECONDS = {"door": 0.5, "dishes": 1.0}


def synth_transient(kind: str, peak: float, rng: np.random.Generator, rate: int = VAD_RATE) -> np.ndarray:
    """A short noise event whose absolute peak is exactly ``peak``.

    ``door``: a low thud (low-passed noise, fast decay) with a click at the start.
    ``dishes``: several short high-frequency clicks that ring briefly, spread over the clip.
    """
    if kind not in TRANSIENT_SECONDS:
        raise ValueError(f"unknown transient kind: {kind}")
    n = int(round(TRANSIENT_SECONDS[kind] * rate))
    t = np.arange(n, dtype=np.float32) / rate
    if kind == "door":
        body = lowpass(rng.standard_normal(n).astype(np.float32), rate, 300.0) * np.exp(-t / 0.08)
        click = np.zeros(n, dtype=np.float32)
        k = int(0.004 * rate)
        click[:k] = rng.standard_normal(k).astype(np.float32) * np.linspace(1.0, 0.0, k, dtype=np.float32)
        x = body / max(np.abs(body).max(), 1e-9) + 0.5 * click
    else:  # dishes
        x = np.zeros(n, dtype=np.float32)
        ring = int(0.03 * rate)
        decay = np.exp(-np.arange(ring, dtype=np.float32) / rate / 0.008)
        for _ in range(int(rng.integers(4, 7))):
            at = int(rng.integers(0, n - ring))
            burst = highpass(rng.standard_normal(ring).astype(np.float32), rate, 2000.0) * decay
            x[at : at + ring] += burst * float(rng.uniform(0.4, 1.0))
    return (x * (peak / max(float(np.abs(x).max()), 1e-9))).astype(np.float32)


# ------------------------------------------------------------------- manifest


@dataclass(frozen=True)
class ClipSpec:
    path: Path
    expect_interrupt: bool
    label: str

    @property
    def name(self) -> str:
        return self.path.stem


def parse_manifest(text: str, base_dir: Path) -> list[ClipSpec]:
    data = json.loads(text)
    if not isinstance(data, list):
        raise ValueError("manifest must be a JSON list")
    clips = []
    for i, item in enumerate(data):
        if not isinstance(item, dict) or "path" not in item or not isinstance(item.get("expect_interrupt"), bool):
            raise ValueError(f"manifest entry {i} needs a 'path' and a boolean 'expect_interrupt'")
        path = Path(item["path"])
        clips.append(
            ClipSpec(
                path if path.is_absolute() else base_dir / path, item["expect_interrupt"], str(item.get("label", ""))
            )
        )
    return clips


# ------------------------------------------------------------------ VAD and STT


def _frames(x16: np.ndarray):
    from livekit import rtc

    n = int(FRAME_S * VAD_RATE)
    pcm = (np.clip(x16, -1.0, 1.0) * 32767.0).astype(np.int16)
    for i in range(0, len(pcm), n):
        chunk = pcm[i : i + n]
        yield rtc.AudioFrame(data=chunk.tobytes(), sample_rate=VAD_RATE, num_channels=1, samples_per_channel=len(chunk))


async def detect_speech(vad: Any, x16: np.ndarray) -> list[tuple[float, float]]:
    """Speech spans (start_s, end_s) from the Silero plugin's offline stream."""
    from livekit.agents import vad as vad_api

    padded = np.concatenate([x16, np.zeros(int(TAIL_S * VAD_RATE), dtype=np.float32)])
    spans: list[tuple[float, float]] = []

    async def collect(stream: Any) -> None:
        start: float | None = None
        async for ev in stream:
            if ev.type == vad_api.VADEventType.START_OF_SPEECH:
                start = max(0.0, ev.timestamp - ev.speech_duration)
            elif ev.type == vad_api.VADEventType.END_OF_SPEECH and start is not None:
                spans.append((start, max(start, ev.timestamp - ev.silence_duration)))
                start = None
        if start is not None:
            spans.append((start, len(x16) / VAD_RATE))

    stream = vad.stream()
    reader = asyncio.create_task(collect(stream))
    for frame in _frames(padded):
        stream.push_frame(frame)
    stream.end_input()
    await reader
    await stream.aclose()
    return spans


def transcribe(client: httpx.Client, url: str, model: str, wav: bytes) -> str:
    resp = client.post(url, files={"file": ("segment.wav", wav, "audio/wav")}, data={"model": model})
    resp.raise_for_status()
    return str(resp.json().get("text", "")).strip()


def replay_clip(
    spec: ClipSpec, vad: Any, client: httpx.Client, asr_url: str, asr_model: str, denoise_lib: str | None
) -> dict:
    """Decode, optionally denoise, find speech and transcribe each segment. Never raises."""
    out: dict = {"name": spec.name, "label": spec.label, "expect_interrupt": spec.expect_interrupt}
    try:
        x, rate = decode_wav(spec.path.read_bytes())
        x16 = resample(x, rate, VAD_RATE)
        if denoise_lib:
            x16 = denoise(x16, denoise_lib)
        out["duration_s"] = len(x16) / VAD_RATE
        segments = []
        for start, end in asyncio.run(detect_speech(vad, x16)):
            a = max(0, int((start - ASR_PAD_S) * VAD_RATE))
            b = min(len(x16), int((end + ASR_PAD_S) * VAD_RATE))
            text = transcribe(client, asr_url, asr_model, encode_wav(x16[a:b], VAD_RATE))
            segments.append({"start_s": start, "end_s": end, "words": len(text.split()), "text": text})
        out["segments"] = segments
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


# --------------------------------------------------------------------- scoring


def evaluate(clips: list[dict], grid: list[GateConfig]) -> list[dict]:
    ok = [c for c in clips if "error" not in c]
    results = [
        (c["name"], c["expect_interrupt"], [Segment(s["start_s"], s["end_s"], s["words"]) for s in c["segments"]])
        for c in ok
    ]
    minutes = sum(c["duration_s"] for c in ok if not c["expect_interrupt"]) / 60.0
    rows = []
    for cfg in grid:
        row = score(results, cfg, minutes)
        rows.append({"min_duration_s": cfg.min_duration_s, "min_words": cfg.min_words, **row})
    return rows


def make_grid(durations: list[float], words: list[int]) -> list[GateConfig]:
    return [GateConfig(d, w) for d in durations for w in words]


def format_table(rows: list[dict]) -> str:
    lines = [f"{'min_duration_s':>14} {'min_words':>9} {'false/min':>10} {'false':>6} {'missed':>7} {'caught':>7}"]
    lines.extend(
        f"{r['min_duration_s']:>14.2f} {r['min_words']:>9d} {r['false_per_min']:>10.2f} "
        f"{r['false_interrupts']:>6d} {r['missed']:>7d} {r['caught']:>7d}"
        for r in rows
    )
    return "\n".join(lines)


# ------------------------------------------------------------------- synthesis


def synth_set(
    speak: Callable[[str, str], np.ndarray],
    caller_voice: str,
    distractor_voice: str,
    seed: int,
) -> list[tuple[str, str, bool, np.ndarray]]:
    """Build the synthetic clips as (name, label, expect_interrupt, 16 kHz samples).

    ``speak(text, voice)`` returns 16 kHz mono speech. Deterministic for a given
    ``seed`` and deterministic ``speak``.
    """
    rng = np.random.default_rng(seed)
    pad = int(0.5 * VAD_RATE)
    tv_gain = 10.0 ** (TV_DB / 20.0)

    def caller(text: str) -> np.ndarray:
        return scale_to_rms(speak(text, caller_voice), CALLER_RMS)

    def tv(sentences: list[str]) -> np.ndarray:
        x = np.concatenate([speak(s, distractor_voice) for s in sentences])
        return lowpass(scale_to_rms(x, CALLER_RMS * tv_gain), VAD_RATE, TV_CUTOFF_HZ)

    def frame(signal: np.ndarray) -> np.ndarray:
        n = len(signal) + 2 * pad
        base = room_noise(n, rng)
        base[pad : pad + len(signal)] += signal
        return base

    clips: list[tuple[str, str, bool, np.ndarray]] = []
    for i in range(4):
        pick = [TV_SENTENCES[(i + j) % len(TV_SENTENCES)] for j in range(1 + i % 3)]
        clips.append((f"tv_{i}", "tv", False, frame(tv(pick))))
    for kind in ("door", "dishes"):
        for i, peak in enumerate((0.1, 0.3, 0.6)):
            clips.append((f"{kind}_{i}", kind, False, frame(synth_transient(kind, peak, rng))))
    for i, phrase in enumerate(CALLER_PHRASES):
        clips.append((f"caller_{i}", "caller", True, frame(caller(phrase))))
    for i, phrase in enumerate(CALLER_PHRASES):
        background = tv([TV_SENTENCES[i], TV_SENTENCES[i + 1]])
        voice = caller(phrase)
        lead = int(1.0 * VAD_RATE)  # the TV is already on when the caller cuts in
        mix = np.zeros(max(len(background), lead + len(voice)), dtype=np.float32)
        mix[: len(background)] += background
        mix[lead : lead + len(voice)] += voice
        clips.append((f"caller_over_tv_{i}", "caller_over_tv", True, frame(mix)))
    return clips


def write_synth_set(clips: list[tuple[str, str, bool, np.ndarray]], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for name, label, expect, samples in clips:
        (out_dir / f"{name}.wav").write_bytes(encode_wav(samples, VAD_RATE))
        manifest.append({"path": f"{name}.wav", "expect_interrupt": expect, "label": label})
    path = out_dir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return path


def tts_speaker(client: httpx.Client, url: str) -> Callable[[str, str], np.ndarray]:
    def speak(text: str, voice: str) -> np.ndarray:
        resp = client.post(url, json={"input": text, "voice": voice, "response_format": "wav"})
        resp.raise_for_status()
        x, rate = decode_wav(resp.content)
        return resample(x, rate, VAD_RATE)

    return speak


# ------------------------------------------------------------------------- CLI


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--manifest", type=Path, help="clips.json: [{path, expect_interrupt, label}]")
    src.add_argument("--synth", type=Path, metavar="DIR", help="generate a synthetic set into DIR, then replay it")
    p.add_argument("--asr-url", default="http://localhost:5001/v1/audio/transcriptions")
    p.add_argument("--asr-model", default="whisper-1")
    p.add_argument("--tts-url", default="http://localhost:5002/v1/audio/speech")
    p.add_argument("--caller-voice", default="alloy")
    p.add_argument("--distractor-voice", default="echo")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--denoise-lib", help="DeepFilterNet LADSPA library; denoise each clip first (Linux only)")
    p.add_argument("--durations", default="0.5,0.8,1.0", help="comma-separated min_duration values (s)")
    p.add_argument("--words", default="0,2,3", help="comma-separated min_words values")
    p.add_argument("--out", type=Path, help="write results JSON here")
    p.add_argument("--timeout", type=float, default=60.0, help="HTTP timeout per request (s)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    grid = make_grid([float(v) for v in args.durations.split(",")], [int(v) for v in args.words.split(",")])
    with httpx.Client(timeout=args.timeout) as client:
        if args.synth:
            manifest = write_synth_set(
                synth_set(tts_speaker(client, args.tts_url), args.caller_voice, args.distractor_voice, args.seed),
                args.synth,
            )
            print(f"wrote synthetic set to {args.synth}", file=sys.stderr)
        else:
            manifest = args.manifest
        specs = parse_manifest(manifest.read_text(), manifest.parent)

        from livekit.plugins import silero

        vad = silero.VAD.load()
        clips = []
        for spec in specs:
            result = replay_clip(spec, vad, client, args.asr_url, args.asr_model, args.denoise_lib)
            clips.append(result)
            note = result.get("error") or f"{len(result['segments'])} segment(s)"
            print(f"{spec.name} [{spec.label}]: {note}", file=sys.stderr)

    rows = evaluate(clips, grid)
    failed = [c["name"] for c in clips if "error" in c]
    print(format_table(rows))
    if failed:
        print(f"\n{len(failed)} clip(s) failed and are excluded from the scores: {', '.join(failed)}")
    if args.out:
        args.out.write_text(json.dumps({"grid": rows, "clips": clips}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
