"""Noise suppression in front of VAD and STT.

The caller's audio passes through a frame filter before the session sees it,
so turn detection and transcription both work on the cleaned signal. One
filter today: DeepFilterNet 3 through its LADSPA build, a self-contained
shared library with the model compiled in (no torch, no extra Python
packages), driven with ctypes.

The filter must never cost a call. A library that fails to load, or a frame
that fails to process, turns the filter off for the rest of the call and the
raw audio passes through.
"""

from __future__ import annotations

import asyncio
import ctypes
import logging
import time
from collections.abc import Callable
from typing import Any

import numpy as np
from livekit import rtc
from livekit.agents.voice import io

from voice_agent import metrics

logger = logging.getLogger("voice_agent")

SAMPLE_RATE = 48000  # DeepFilterNet's only rate
HOP = 480  # 10 ms at 48 kHz: the filter's frame


class _Desc(ctypes.Structure):
    pass


_HANDLE = ctypes.c_void_p
_FLOATS = ctypes.POINTER(ctypes.c_float)
_Desc._fields_ = [
    ("UniqueID", ctypes.c_ulong),
    ("Label", ctypes.c_char_p),
    ("Properties", ctypes.c_int),
    ("Name", ctypes.c_char_p),
    ("Maker", ctypes.c_char_p),
    ("Copyright", ctypes.c_char_p),
    ("PortCount", ctypes.c_ulong),
    ("PortDescriptors", ctypes.POINTER(ctypes.c_int)),
    ("PortNames", ctypes.POINTER(ctypes.c_char_p)),
    ("PortRangeHints", ctypes.c_void_p),
    ("ImplementationData", ctypes.c_void_p),
    ("instantiate", ctypes.CFUNCTYPE(_HANDLE, ctypes.POINTER(_Desc), ctypes.c_ulong)),
    ("connect_port", ctypes.CFUNCTYPE(None, _HANDLE, ctypes.c_ulong, _FLOATS)),
    ("activate", ctypes.CFUNCTYPE(None, _HANDLE)),
    ("run", ctypes.CFUNCTYPE(None, _HANDLE, ctypes.c_ulong)),
    ("run_adding", ctypes.c_void_p),
    ("set_run_adding_gain", ctypes.c_void_p),
    ("deactivate", ctypes.CFUNCTYPE(None, _HANDLE)),
    ("cleanup", ctypes.CFUNCTYPE(None, _HANDLE)),
]
_PORT_INPUT, _PORT_CONTROL, _PORT_AUDIO = 1, 4, 8


class DeepFilter:
    """One DeepFilterNet instance (keeps per-call state). ``process`` takes exactly HOP samples."""

    LABEL = b"deep_filter_mono"

    def __init__(self, library: str, *, attenuation_limit_db: float) -> None:
        lib = ctypes.CDLL(library)
        lib.ladspa_descriptor.restype = ctypes.POINTER(_Desc)
        lib.ladspa_descriptor.argtypes = [ctypes.c_ulong]
        desc = None
        index = 0
        while True:
            candidate = lib.ladspa_descriptor(index)
            if not candidate:
                break
            if candidate.contents.Label == self.LABEL:
                desc = candidate
                break
            index += 1
        if desc is None:
            raise RuntimeError("no deep_filter_mono plugin in the library")
        self._lib = lib  # keep the library loaded as long as the instance lives
        self._desc = desc.contents
        self._handle = self._desc.instantiate(desc, SAMPLE_RATE)
        if not self._handle:
            raise RuntimeError("the noise filter did not instantiate")
        self._in = (ctypes.c_float * HOP)()
        self._out = (ctypes.c_float * HOP)()
        # The plugin's own defaults, except the attenuation limit (how far noise is pushed down).
        controls = {
            b"Attenuation Limit (dB)": attenuation_limit_db,
            b"Min processing threshold (dB)": -15.0,
            b"Max ERB processing threshold (dB)": 35.0,
            b"Max DF processing threshold (dB)": 35.0,
            b"Min Processing Buffer (frames)": 0.0,
            b"Post Filter Beta": 0.0,
        }
        self._controls: list[ctypes.c_float] = []
        d = self._desc
        for port in range(d.PortCount):
            kind = d.PortDescriptors[port]
            if kind & _PORT_CONTROL:
                value = ctypes.c_float(controls.get(d.PortNames[port], 0.0))
                self._controls.append(value)
                d.connect_port(self._handle, port, ctypes.cast(ctypes.pointer(value), _FLOATS))
            elif kind & _PORT_AUDIO:
                buf = self._in if kind & _PORT_INPUT else self._out
                d.connect_port(self._handle, port, ctypes.cast(buf, _FLOATS))
        if d.activate:
            d.activate(self._handle)

    @property
    def closed(self) -> bool:
        return not self._handle

    def process(self, hop: np.ndarray) -> np.ndarray:
        if not self._handle:
            raise RuntimeError("the noise filter is closed")
        samples = np.ascontiguousarray(hop, dtype=np.float32)  # held: memmove reads its buffer
        if samples.size != HOP:
            raise ValueError(f"expected {HOP} samples, got {samples.size}")
        ctypes.memmove(self._in, samples.ctypes.data, HOP * 4)
        self._desc.run(self._handle, HOP)
        return np.ctypeslib.as_array(self._out).astype(np.float32, copy=True)

    def close(self) -> None:
        if self._handle:
            if self._desc.deactivate:
                self._desc.deactivate(self._handle)
            self._desc.cleanup(self._handle)
            self._handle = None


class HopBuffer:
    """Runs a per-hop filter over frames of any length; each output frame has its input's length.

    Leftover samples wait for the next frame. The output starts one hop of
    silence ahead so every frame can be filled: 10 ms of extra delay, once.
    """

    def __init__(self, process: Callable[[np.ndarray], np.ndarray]) -> None:
        self._process = process
        self._pending = np.zeros(0, dtype=np.float32)
        self._ready = np.zeros(HOP, dtype=np.float32)

    def feed(self, samples: np.ndarray) -> np.ndarray:
        self._pending = np.concatenate([self._pending, samples.astype(np.float32)])
        hops = len(self._pending) // HOP
        if hops:
            done = [self._process(self._pending[i * HOP : (i + 1) * HOP]) for i in range(hops)]
            self._pending = self._pending[hops * HOP :]
            self._ready = np.concatenate([self._ready, *done])
        n = len(samples)
        out, self._ready = self._ready[:n], self._ready[n:]
        if len(out) < n:  # cannot happen once primed; never return a short frame
            out = np.concatenate([out, np.zeros(n - len(out), dtype=np.float32)])
        return out


class DenoisedAudioInput(io.AudioInput):
    """Wraps the session's audio input and filters every 48 kHz mono frame.

    ``prebuilt`` is a filter created off the event loop at session start (building one
    takes a few hundred ms, which would block the loop on the first frame). Without it
    ``make_filter`` is called once, on the first frame, so a library that cannot load
    fails inside the call (pass-through), not at session start.
    """

    def __init__(
        self,
        source: io.AudioInput,
        make_filter: Callable[[], Any],
        *,
        prebuilt: Any = None,
        input_gain_db: float = 0.0,
    ) -> None:
        super().__init__(label="denoised", source=source)
        self._gain = 10.0 ** (input_gain_db / 20.0) if input_gain_db else 1.0  # 1.0: the signal is untouched
        self._make_filter = make_filter
        self._buffer: HopBuffer | None = None
        self._filter: Any = prebuilt
        if prebuilt is not None:
            self._buffer = HopBuffer(prebuilt.process)
        self._failed = False

    async def __anext__(self) -> rtc.AudioFrame:
        frame = await super().__anext__()
        if self._failed:
            return frame
        if frame.sample_rate != SAMPLE_RATE or frame.num_channels != 1:
            logger.warning("noise filter off: unexpected audio %s Hz x%s", frame.sample_rate, frame.num_channels)
            self._fail("format")
            return frame
        if self._buffer is None:
            try:
                self._filter = self._make_filter()
            except Exception:
                logger.exception("noise filter could not load; raw audio for this call")
                self._fail("load")
                return frame
            self._buffer = HopBuffer(self._filter.process)
        if getattr(self._filter, "closed", False):
            # Shutdown closed the filter while frames are still being pulled: pass them through quietly.
            self.close()
            return frame
        try:
            started = time.perf_counter()
            samples = np.frombuffer(frame.data, dtype=np.int16).astype(np.float32) / 32768.0
            if samples.size:
                metrics.INPUT_PEAK.observe(float(np.max(np.abs(samples))))
            if self._gain != 1.0:  # a phone line that clips is turned down before the filter, never past full scale
                samples = np.clip(samples * self._gain, -1.0, 1.0)
            cleaned = self._buffer.feed(samples)
            metrics.NOISE_FILTER_SECONDS.observe(time.perf_counter() - started)
        except Exception:
            logger.exception("noise filter failed; raw audio for the rest of this call")
            self._fail("error")
            return frame
        pcm = (np.clip(cleaned, -1.0, 1.0) * 32767.0).astype(np.int16)
        return rtc.AudioFrame(
            data=pcm.tobytes(),
            sample_rate=SAMPLE_RATE,
            num_channels=1,
            samples_per_channel=len(pcm),
        )

    def _fail(self, reason: str) -> None:
        metrics.NOISE_FILTER_FAILURES.labels(reason=reason).inc()
        self.close()

    def close(self) -> None:
        """Stop filtering for good (frames still being pulled at shutdown pass through raw)."""
        self._failed = True
        self._buffer = None
        if self._filter is not None:
            try:
                self._filter.close()
            except Exception:
                pass
            self._filter = None


async def build_filter_off_loop(make_filter: Callable[[], Any]) -> Any:
    """A filter built on a worker thread, or None when it cannot be (the lazy path then reports it)."""
    try:
        return await asyncio.to_thread(make_filter)
    except Exception:
        logger.warning("noise filter not preloaded; it will be tried on the first frame", exc_info=True)
        return None


def start_filter_build(
    make_filter: Callable[[], Any], add_shutdown_callback: Callable[[Any], Any]
) -> asyncio.Future[Any]:
    """Build the filter in the background and make sure it is closed with the call.

    The close is registered now, before anything can fail: a session that fails to start or is
    cancelled would otherwise leave a built filter nobody owns. ``close`` is idempotent, so the
    input wrapper closing it too is harmless.
    """
    task = asyncio.ensure_future(build_filter_off_loop(make_filter))

    async def _close() -> None:
        try:
            built = await task
        except asyncio.CancelledError:
            return
        if built is not None:
            built.close()

    add_shutdown_callback(_close)
    return task


def noise_filter_mode(raw: str) -> str:
    mode = raw.strip().lower()
    if mode not in ("off", "deepfilter"):
        raise ValueError(f"unknown AGENT_NOISE_FILTER {raw!r}: expected 'off' or 'deepfilter'")
    return mode
