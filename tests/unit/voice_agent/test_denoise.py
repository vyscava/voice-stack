"""Tests for the noise filter wrapper (voice_agent/denoise.py).

The real DeepFilterNet library is Linux-only and is checked in the agent image
(scripts/assert_runtime.py); these tests drive the buffering and the
fail-safe paths with stand-in filters, and the real library when it is present.
"""

from __future__ import annotations

import asyncio
import os

import numpy as np
import pytest
from livekit import rtc
from livekit.agents.voice import io

from voice_agent import metrics
from voice_agent.denoise import HOP, SAMPLE_RATE, DeepFilter, DenoisedAudioInput, HopBuffer, noise_filter_mode


class Source(io.AudioInput):
    def __init__(self, frames: list[rtc.AudioFrame]) -> None:
        super().__init__(label="source")
        self._frames = list(frames)

    async def __anext__(self) -> rtc.AudioFrame:
        if not self._frames:
            raise StopAsyncIteration
        return self._frames.pop(0)


def frame(samples: np.ndarray, rate: int = SAMPLE_RATE, channels: int = 1) -> rtc.AudioFrame:
    pcm = (samples * 32767).astype(np.int16)
    return rtc.AudioFrame(
        data=pcm.tobytes(), sample_rate=rate, num_channels=channels, samples_per_channel=len(pcm) // channels
    )


def as_float(f: rtc.AudioFrame) -> np.ndarray:
    return np.frombuffer(f.data, dtype=np.int16).astype(np.float32) / 32768


class Halve:
    """Stand-in filter: halves every sample, counts hops."""

    def __init__(self) -> None:
        self.hops = 0
        self.closed = False

    def process(self, hop: np.ndarray) -> np.ndarray:
        assert hop.shape == (HOP,)
        self.hops += 1
        return hop * 0.5

    def close(self) -> None:
        self.closed = True


def drain(inp: io.AudioInput, n: int) -> list[rtc.AudioFrame]:
    async def run() -> list[rtc.AudioFrame]:
        return [await inp.__anext__() for _ in range(n)]

    return asyncio.run(run())


def test_hop_buffer_keeps_frame_lengths_and_delays_by_one_hop():
    buf = HopBuffer(lambda hop: hop)
    signal = np.arange(2400 * 3, dtype=np.float32) / 10000
    out = np.concatenate([buf.feed(signal[i : i + 2400]) for i in range(0, len(signal), 2400)])
    assert len(out) == len(signal)
    assert np.allclose(out[:HOP], 0)  # one hop of priming silence
    assert np.allclose(out[HOP:], signal[: len(signal) - HOP])


def test_hop_buffer_handles_frames_that_are_not_whole_hops():
    buf = HopBuffer(lambda hop: hop)
    sizes = [100, 700, 480, 1, 959, 1200]
    signal = np.arange(sum(sizes), dtype=np.float32) / 10000
    pos, outs = 0, []
    for n in sizes:
        out = buf.feed(signal[pos : pos + n])
        assert len(out) == n
        outs.append(out)
        pos += n
    out = np.concatenate(outs)
    # every output sample after the priming hop is the input one hop earlier, in order
    assert np.allclose(out[HOP:], signal[: len(out) - HOP])


def test_denoised_input_filters_48k_mono_frames():
    halve = Halve()
    samples = np.full(2400, 0.4, dtype=np.float32)
    inp = DenoisedAudioInput(Source([frame(samples), frame(samples)]), lambda: halve)
    first, second = drain(inp, 2)
    assert first.sample_rate == SAMPLE_RATE and first.samples_per_channel == 2400
    assert np.allclose(as_float(second), 0.2, atol=1e-3)  # halved, after the priming hop
    assert halve.hops == 10


def test_filter_that_cannot_load_passes_raw_audio(monkeypatch):
    failures = metrics.NOISE_FILTER_FAILURES.labels(reason="load")
    before = failures._value.get()

    def broken():
        raise OSError("cannot open shared object")

    samples = np.full(2400, 0.4, dtype=np.float32)
    inp = DenoisedAudioInput(Source([frame(samples), frame(samples)]), broken)
    first, second = drain(inp, 2)
    assert np.allclose(as_float(first), 0.4, atol=1e-3) and np.allclose(as_float(second), 0.4, atol=1e-3)
    assert failures._value.get() == before + 1  # counted once, then plain pass-through


def test_filter_error_mid_call_switches_to_raw_audio_and_closes():
    class Breaks(Halve):
        def process(self, hop):
            if self.hops >= 5:
                raise RuntimeError("boom")
            return super().process(hop)

    breaks = Breaks()
    samples = np.full(2400, 0.4, dtype=np.float32)
    inp = DenoisedAudioInput(Source([frame(samples) for _ in range(3)]), lambda: breaks)
    _, second, third = drain(inp, 3)
    assert np.allclose(as_float(second), 0.4, atol=1e-3)  # the failing frame itself is raw
    assert np.allclose(as_float(third), 0.4, atol=1e-3)
    assert breaks.closed


def test_wrong_rate_passes_through_untouched():
    halve = Halve()
    samples = np.full(1200, 0.4, dtype=np.float32)
    inp = DenoisedAudioInput(Source([frame(samples, rate=24000)]), lambda: halve)
    (out,) = drain(inp, 1)
    assert out.sample_rate == 24000 and np.allclose(as_float(out), 0.4, atol=1e-3)
    assert halve.hops == 0


@pytest.mark.parametrize("raw,expected", [("off", "off"), (" DeepFilter ", "deepfilter")])
def test_noise_filter_mode(raw, expected):
    assert noise_filter_mode(raw) == expected


def test_noise_filter_mode_rejects_typos():
    with pytest.raises(ValueError):
        noise_filter_mode("deepfiltr")


LIB = os.environ.get("AGENT_NOISE_FILTER_LIB", "/app/lib/libdeep_filter_ladspa.so")


@pytest.mark.skipif(not os.path.exists(LIB), reason="DeepFilterNet library not present (checked in the agent image)")
def test_real_library_reduces_noise():
    rng = np.random.default_rng(0)
    t = np.arange(SAMPLE_RATE * 2) / SAMPLE_RATE
    tone = (0.3 * np.sin(2 * np.pi * 220 * t) * (np.sin(2 * np.pi * 3 * t) > 0)).astype(np.float32)
    noise = (0.05 * rng.standard_normal(len(t))).astype(np.float32)
    filt = DeepFilter(LIB, attenuation_limit_db=100.0)
    buf = HopBuffer(filt.process)
    out = np.concatenate([buf.feed((tone + noise)[i : i + 2400]) for i in range(0, len(t), 2400)])
    filt.close()
    quiet = tone == 0  # where only noise is present, the filter must take most of it out
    assert np.sqrt(np.mean(out[quiet][SAMPLE_RATE // 2 :] ** 2)) < 0.5 * np.sqrt(np.mean(noise[quiet] ** 2))


def test_frames_after_close_pass_through_without_touching_the_filter():
    # Shutdown closes the filter while the session may still pull frames: they must
    # pass through raw, never reach a cleaned-up native instance.
    class Strict(Halve):
        def process(self, hop):
            assert not self.closed, "processed after close"
            return super().process(hop)

    strict = Strict()
    samples = np.full(2400, 0.4, dtype=np.float32)
    inp = DenoisedAudioInput(Source([frame(samples), frame(samples)]), lambda: strict)
    (first,) = drain(inp, 1)
    inp.close()
    inp.close()  # idempotent
    (second,) = drain(inp, 1)
    assert strict.closed and strict.hops == 5
    assert np.allclose(as_float(second), 0.4, atol=1e-3)


def test_unexpected_format_is_counted_as_format():
    failures = metrics.NOISE_FILTER_FAILURES.labels(reason="format")
    before = failures._value.get()
    inp = DenoisedAudioInput(Source([frame(np.zeros(1200, dtype=np.float32), rate=24000)]), Halve)
    drain(inp, 1)
    assert failures._value.get() == before + 1
