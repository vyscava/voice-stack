"""Busy synthesis slots: wait in a bounded FIFO queue, or refuse with 429.

A client that reads a reply aloud asks for every sentence at once. Refusing
everything beyond the slot count loses those sentences; queueing without a
bound only moves the failure to memory.
"""

import asyncio

import pytest
from fastapi import HTTPException

from core.settings import get_settings
from tts import engine_factory

pytestmark = pytest.mark.asyncio


@pytest.fixture
def one_slot(monkeypatch):
    def configure(queue_max, timeout_s=5.0):
        settings = get_settings()
        monkeypatch.setattr(settings, "TTS_QUEUE_MAX", queue_max)
        monkeypatch.setattr(settings, "TTS_QUEUE_TIMEOUT_S", timeout_s)
        monkeypatch.setattr(engine_factory, "_engine", object())
        semaphore = asyncio.Semaphore(1)
        monkeypatch.setattr(engine_factory, "_semaphore", semaphore)
        monkeypatch.setattr(engine_factory, "_waiting", 0)
        return semaphore

    return configure


async def _settle():
    for _ in range(5):
        await asyncio.sleep(0)


async def _refused(call):
    with pytest.raises(HTTPException) as caught:
        await call
    assert caught.value.status_code == 429
    assert caught.value.headers["Retry-After"]


def test_queue_is_off_by_default():
    assert get_settings().__class__.model_fields["TTS_QUEUE_MAX"].default == 0


async def test_without_a_queue_a_busy_server_refuses_at_once(one_slot):
    one_slot(queue_max=0)
    await engine_factory.acquire_engine()
    await _refused(engine_factory.acquire_engine())


async def test_waiters_are_served_in_arrival_order(one_slot):
    one_slot(queue_max=3)
    await engine_factory.acquire_engine()
    served = []

    async def sentence(number):
        await engine_factory.acquire_engine()
        served.append(number)
        engine_factory.release_engine()

    tasks = []
    for number in range(3):
        tasks.append(asyncio.create_task(sentence(number)))
        await _settle()
    assert served == []
    engine_factory.release_engine()
    await asyncio.wait_for(asyncio.gather(*tasks), 2)
    assert served == [0, 1, 2]
    assert engine_factory._waiting == 0


async def test_a_full_queue_refuses_the_next_request(one_slot):
    one_slot(queue_max=1)
    await engine_factory.acquire_engine()
    waiter = asyncio.create_task(engine_factory.acquire_engine())
    await _settle()
    await _refused(engine_factory.acquire_engine())
    engine_factory.release_engine()
    await asyncio.wait_for(waiter, 2)


async def test_a_wait_that_runs_out_refuses_and_keeps_the_slot_count(one_slot):
    semaphore = one_slot(queue_max=1, timeout_s=0.05)
    await engine_factory.acquire_engine()
    await _refused(engine_factory.acquire_engine())
    assert engine_factory._waiting == 0
    engine_factory.release_engine()
    assert semaphore._value == 1


async def test_a_cancelled_waiter_leaves_no_trace(one_slot):
    semaphore = one_slot(queue_max=1)
    await engine_factory.acquire_engine()
    waiter = asyncio.create_task(engine_factory.acquire_engine())
    await _settle()
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert engine_factory._waiting == 0
    engine_factory.release_engine()
    assert semaphore._value == 1


async def test_the_health_endpoint_reports_the_queue(monkeypatch):
    """Queued callers are invisible in active_requests: a slot is held or not.
    A request waiting on a busy engine looked like normal load until it timed
    out into a 429 (#44).

    Asserts the payload MIRRORS the settings this process actually runs with,
    rather than a literal the test itself injected: `tts.app` binds `settings`
    at import, so a fixture patching `get_settings()` can hand back a different
    object and the literal would be testing the fixture, not the code (this is
    what failed the full-suite run).
    """
    import json

    import tts.app as tts_app

    monkeypatch.setattr(tts_app.settings, "TTS_QUEUE_MAX", 4, raising=False)
    monkeypatch.setattr(tts_app.settings, "TTS_QUEUE_TIMEOUT_S", 7.5, raising=False)
    engine_factory._waiting = 0
    try:
        payload = json.loads((await tts_app.detailed_health()).body)
        assert payload["concurrency"]["queued_requests"] == 0
        assert payload["concurrency"]["queue_max"] == 4
        assert payload["concurrency"]["queue_timeout_s"] == 7.5

        engine_factory._waiting = 2
        payload = json.loads((await tts_app.detailed_health()).body)
        assert payload["concurrency"]["queued_requests"] == 2
    finally:
        engine_factory._waiting = 0
