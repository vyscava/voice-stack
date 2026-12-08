"""Batch ASR keeps no recording and no transcript at rest.

Both batch recognisers are sent private audio (calls, dictation, the owner's voice
notes). Starlette spools any upload over 1 MiB to ``/tmp`` and the FFmpeg fallback
stages audio there, so ``/tmp`` is memory-backed, the container cannot swap or dump
core, and no transcript is cached.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

DEPLOY = Path(__file__).resolve().parents[3] / "compose" / "deploy"

pytestmark = [pytest.mark.unit, pytest.mark.asr]


@pytest.fixture(params=["asr.yml", "asr-gpu.yml"])
def service(request: pytest.FixtureRequest) -> dict:
    (found,) = yaml.safe_load((DEPLOY / request.param).read_text(encoding="utf-8"))["services"].values()
    return found


def _bytes(size: str) -> int:
    return int(size[:-1]) * {"m": 1024**2, "g": 1024**3}[size[-1].lower()]


def test_no_transcript_is_cached(service: dict) -> None:
    assert service["environment"]["ASR_CACHE_ENABLED"] == "false"
    assert service["environment"]["ASR_CACHE_MAX_ITEMS"] == "0"


def test_uploads_stay_in_memory(service: dict) -> None:
    (mount,) = service["tmpfs"]
    path, options = mount.split(":", 1)
    assert path == "/tmp"
    size = _bytes(dict(o.split("=") for o in options.split(","))["size"])
    # every concurrent upload, and the copy the FFmpeg fallback stages, fit
    env = service["environment"]
    at_once = int(env["ASR_MAX_CONCURRENT_REQUESTS"]) * 2 * int(env["MAX_UPLOAD_SIZE_MB"]) * 1024**2
    assert at_once <= size
    assert size < _bytes(service["deploy"]["resources"]["limits"]["memory"])


def test_nothing_reaches_the_disk_through_swap_or_a_core_dump(service: dict) -> None:
    assert _bytes(service["memswap_limit"]) == _bytes(service["deploy"]["resources"]["limits"]["memory"])
    assert service["mem_swappiness"] == 0
    assert service["ulimits"]["core"] == 0


def test_a_full_tmp_is_unhealthy(service: dict) -> None:
    # an empty file (touch) needs no data block, so it succeeds on a full tmpfs
    assert "echo x > /tmp/" in " ".join(service["healthcheck"]["test"])
