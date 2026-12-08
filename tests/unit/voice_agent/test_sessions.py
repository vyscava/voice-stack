"""One brain session per verified caller: identity, expiry, spoken reset, isolation."""

from types import SimpleNamespace

import pytest
from livekit import rtc

from core.settings import Settings
from voice_agent import metrics
from voice_agent.sessions import CallerSessions, CallSession, is_reset_phrase, verified_caller

PHRASES = "new session|clear session|nova sessão"


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def store(tmp_path=None, *, clock=None, ttl_s=3600.0, max_requests=30) -> CallerSessions:
    path = str(tmp_path / "sessions.json") if tmp_path else ""
    return CallerSessions(secret="k" * 32, ttl_s=ttl_s, max_requests=max_requests, path=path, clock=clock or Clock())


def resets(reason: str) -> float:
    return metrics.SESSION_RESETS.labels(reason=reason)._value.get()


# ---- the store -------------------------------------------------------------------------


def test_the_same_caller_keeps_the_same_session():
    s = store()
    first, rolled = s.open("assert/alice")
    assert rolled is None
    assert s.open("assert/alice") == (first, None)


def test_the_session_id_has_the_agreed_shape_and_never_the_caller():
    key, _ = store().open("trunk1/15550001234")
    prefix, caller_hash, nonce = key.split("-")
    assert prefix == "caller" and len(caller_hash) == 16 and len(nonce) == 8
    assert int(caller_hash, 16) >= 0 and int(nonce, 16) >= 0
    assert "1234" not in key.split("-")[0]


def test_two_callers_never_share_a_session():
    s = store()
    alice, _ = s.open("assert/alice")
    bob, _ = s.open("assert/bob")
    assert alice != bob
    assert alice.split("-")[1] != bob.split("-")[1]
    s.reset("assert/bob")
    assert s.open("assert/alice") == (alice, None)


def test_idle_past_the_ttl_starts_a_new_session():
    clock = Clock()
    s = store(clock=clock, ttl_s=100)
    first, _ = s.open("assert/alice")
    clock.now += 99
    assert s.open("assert/alice") == (first, None)  # idle time, not age: each use restarts it
    clock.now += 99
    assert s.open("assert/alice") == (first, None)
    clock.now += 101
    second, rolled = s.open("assert/alice")
    assert rolled == "ttl" and second != first
    assert second.split("-")[1] == first.split("-")[1]


def test_a_session_that_took_its_share_of_requests_is_replaced():
    s = store(max_requests=2)
    first, _ = s.open("assert/alice")
    s.count(first)
    assert s.open("assert/alice") == (first, None)
    s.count(first)
    second, rolled = s.open("assert/alice")
    assert rolled == "length" and second != first
    assert s.open("assert/alice") == (second, None)


def test_requests_of_another_session_do_not_count():
    s = store(max_requests=1)
    first, _ = s.open("assert/alice")
    s.count(first + "-a2")  # an overlapping ask's throwaway session
    assert s.open("assert/alice") == (first, None)


def test_a_restart_keeps_the_session(tmp_path):
    clock = Clock()
    first, _ = store(tmp_path, clock=clock).open("assert/alice")
    assert store(tmp_path, clock=clock).open("assert/alice") == (first, None)
    on_disk = (tmp_path / "sessions.json").read_text()
    assert "alice" not in on_disk
    assert (tmp_path / "sessions.json").stat().st_mode & 0o777 == 0o600


def test_a_broken_state_file_starts_over_instead_of_failing(tmp_path):
    (tmp_path / "sessions.json").write_text("{not json")
    key, rolled = store(tmp_path).open("assert/alice")
    assert key.startswith("caller-") and rolled is None


def test_a_state_file_that_cannot_be_written_keeps_working_and_warns_once(tmp_path, caplog):
    s = CallerSessions(secret="k", ttl_s=100, max_requests=0, path=str(tmp_path / "no" / "dir" / "s.json"))
    first, _ = s.open("assert/alice")
    assert s.open("assert/alice") == (first, None)
    assert caplog.text.count("session state not saved") == 1


# ---- one call's view --------------------------------------------------------------------


def test_an_unverified_caller_gets_one_session_per_call():
    s = store()
    assert CallSession("call-1", s, lambda: "").key() == "call-1"
    assert CallSession("call-2", s, lambda: "").key() == "call-2"


def test_without_a_store_the_call_id_is_the_session():
    assert CallSession("call-1", None, lambda: "assert/alice").key() == "call-1"


def test_the_next_call_of_a_verified_caller_continues():
    s = store()
    assert (
        CallSession("call-1", s, lambda: "assert/alice").key() == CallSession("call-2", s, lambda: "assert/alice").key()
    )


def test_a_spoken_reset_gives_a_new_session_and_is_counted():
    s = store()
    call = CallSession("call-1", s, lambda: "assert/alice")
    first = call.key()
    before = resets("spoken")
    call.reset()
    assert call.key() != first
    assert resets("spoken") == before + 1
    assert CallSession("call-2", s, lambda: "assert/alice").key() == call.key()


def test_a_reset_without_a_verified_caller_still_starts_fresh():
    call = CallSession("call-1", None, lambda: "")
    call.reset()
    assert call.key() == "call-1-r1"


def test_only_the_length_cap_is_announced_and_only_once():
    clock = Clock()
    s = store(clock=clock, ttl_s=100, max_requests=1)
    call = CallSession("call-1", s, lambda: "assert/alice")
    call.key()
    clock.now += 500
    call.key()  # expired by idle time: a normal fresh start
    assert call.take_notice() is False
    call.turn()
    call.request()
    before = resets("length")
    call.turn()
    assert call.take_notice() is True
    assert call.take_notice() is False
    assert resets("length") == before + 1


def test_the_cap_counts_turns_and_never_splits_one():
    s = store(max_requests=2)
    call = CallSession("call-1", s, lambda: "assert/alice")
    first = call.request()
    assert call.request() == call.request() == first  # one turn, however many requests it takes
    call.turn()
    assert call.request() == first
    assert call.request() == first
    call.turn()  # two turns used it up: the next one starts fresh, and says so first
    assert call.take_notice() is True
    assert call.request() != first


def test_the_next_call_applies_the_cap_without_waiting_for_a_turn():
    s = store(max_requests=1)
    first = CallSession("call-1", s, lambda: "assert/alice").request()
    assert CallSession("call-2", s, lambda: "assert/alice").request() != first


def test_a_reset_shows_in_a_very_long_call_id():
    call = CallSession("call-" + "x" * 80, None, lambda: "")
    call.reset()
    assert call.key()[:64].endswith("-r1")


# ---- who is verified ----------------------------------------------------------------------


def room(attributes, *, kind=rtc.ParticipantKind.PARTICIPANT_KIND_STANDARD):
    participant = SimpleNamespace(attributes=attributes, kind=kind)
    return SimpleNamespace(remote_participants={"p": participant})


def test_an_asserted_attribute_is_a_verified_caller():
    assert verified_caller(room({"voice.caller": "alice"}), Settings()) == "assert/alice"


def test_a_sip_participant_cannot_carry_the_assertion():
    sip = room({"voice.caller": "alice"}, kind=rtc.ParticipantKind.PARTICIPANT_KIND_SIP)
    assert verified_caller(sip, Settings()) == ""


@pytest.mark.parametrize("value", ["a b", "a/b", "x" * 65, ""])
def test_a_malformed_assertion_is_ignored(value):
    assert verified_caller(room({"voice.caller": value}), Settings()) == ""


def test_a_sip_number_counts_only_when_listed():
    sip = room({"sip.trunkID": "t1", "sip.phoneNumber": "100"}, kind=rtc.ParticipantKind.PARTICIPANT_KIND_SIP)
    assert verified_caller(sip, Settings(AGENT_AUDIO_MISSED_CALLERS="")) == ""
    assert verified_caller(sip, Settings(AGENT_AUDIO_MISSED_CALLERS="t1/100")) == "t1/100"


def test_a_web_caller_with_no_attributes_is_nobody():
    assert verified_caller(room({}), Settings()) == ""


# ---- the spoken words ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "said",
    ["new session", "New session.", "Clear session!", "ok, new session please", "Robin, clear session", "Nova sessão."],
)
def test_reset_phrases(said):
    assert is_reset_phrase(said, PHRASES, name="Robin")


@pytest.mark.parametrize(
    "said",
    ["don't clear session", "what is a new session", "clear the session cache on the server", "session", ""],
)
def test_ordinary_speech_is_not_a_reset(said):
    assert not is_reset_phrase(said, PHRASES, name="Robin")
