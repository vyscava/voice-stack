"""The deploy compose file must pass every brain setting through to the container.

A setting the agent reads but the compose file never forwards is silently replaced
by its default: the deploy succeeds and the agent talks to the brain without the
configured value (for example an API key that never arrives, so every turn is 401).
"""

from __future__ import annotations

from pathlib import Path

import yaml

from core.settings import Settings

COMPOSE = Path(__file__).resolve().parents[3] / "compose" / "deploy" / "agent.yml"
BRAIN_PREFIXES = ("AGENT_BRAIN", "AGENT_LLM_", "AGENT_NATS_")
BRAIN_EXTRAS = {"AGENT_SELF_NAME", "AGENT_PEER"}


def _agent_environment() -> dict:
    services = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))["services"]
    (service,) = [s for s in services.values() if "environment" in s]
    return service["environment"]


def test_outbound_call_settings_pass_through():
    env = _agent_environment()
    expected = {
        "AGENT_CALL_TOKEN": "${AGENT_CALL_TOKEN:-}",
        "AGENT_CALL_TRUNK_NAME": "${AGENT_CALL_TRUNK_NAME:-asterisk-out}",
        "AGENT_CALL_TO": "${AGENT_CALL_TO:-}",
        "AGENT_CALL_RING_TIMEOUT_S": "${AGENT_CALL_RING_TIMEOUT_S:-40}",
        "AGENT_CALL_MAX_DURATION_S": "${AGENT_CALL_MAX_DURATION_S:-1800}",
        "AGENT_CALL_QUIET_HOURS": "${AGENT_CALL_QUIET_HOURS:-}",
        "AGENT_CALL_TIMEZONE": "${AGENT_CALL_TIMEZONE:-UTC}",
        "AGENT_CALL_MAX_PER_DAY": "${AGENT_CALL_MAX_PER_DAY:-3}",
        "AGENT_CALL_MIN_INTERVAL_MIN": "${AGENT_CALL_MIN_INTERVAL_MIN:-30}",
        "AGENT_CALL_OPENING_WAIT_S": "${AGENT_CALL_OPENING_WAIT_S:-1.5}",
        "AGENT_CALL_OPENING_FALLBACK": "${AGENT_CALL_OPENING_FALLBACK:-}",
        "AGENT_CALL_CALLER_NAME": "${AGENT_CALL_CALLER_NAME:-}",
        "AGENT_NOISE_FILTER": "${AGENT_NOISE_FILTER:-off}",
        "AGENT_NOISE_FILTER_ATTENUATION_DB": "${AGENT_NOISE_FILTER_ATTENUATION_DB:-100}",
    }
    assert set(expected) <= set(Settings.model_fields)
    assert {name: env[name] for name in expected} == expected


def test_every_brain_setting_is_forwarded():
    brain_settings = {name for name in Settings.model_fields if name.startswith(BRAIN_PREFIXES) or name in BRAIN_EXTRAS}
    assert "AGENT_LLM_API_KEY" in brain_settings
    missing = brain_settings - set(_agent_environment())
    assert not missing, f"settings never reach the container: {sorted(missing)}"


def test_stt_and_preemptive_settings_are_forwarded_with_safe_defaults():
    env = _agent_environment()
    # Streaming by default against the streaming ASR stack (batch is the fallback, and the
    # stack env can still set AGENT_STT_MODE=batch); preemptive generation stays off.
    assert env["AGENT_STT_MODE"] == "${AGENT_STT_MODE:-stream}"
    assert env["AGENT_ASR_STREAM_URL"] == "${AGENT_ASR_STREAM_URL:-ws://voice-stack-asr-stream:5001/v1/stream}"
    assert env["AGENT_ASR_STREAM_FINAL_TIMEOUT_S"] == "${AGENT_ASR_STREAM_FINAL_TIMEOUT_S:-2.0}"
    assert env["AGENT_PREEMPTIVE_GENERATION"] == "${AGENT_PREEMPTIVE_GENERATION:-false}"


def test_api_key_falls_back_to_the_settings_default_not_empty():
    # An empty bearer is not the same as "no key needed": keep the settings default when unset.
    assert _agent_environment()["AGENT_LLM_API_KEY"] == "${AGENT_LLM_API_KEY:-unused}"


def test_stream_url_points_at_the_streaming_asr_stack():
    """The agent's default stream URL must name the service and port the streaming stack really runs."""
    import re

    stream = yaml.safe_load((COMPOSE.parent / "asr-stream.yml").read_text(encoding="utf-8"))
    (service,) = stream["services"].values()
    url = _agent_environment()["AGENT_ASR_STREAM_URL"]
    host, port, path = re.fullmatch(r"\$\{AGENT_ASR_STREAM_URL:-ws://([^:]+):(\d+)(/.*)\}", url).groups()
    assert host == service["container_name"]
    assert port == service["environment"]["ASR_PORT"]
    assert path == "/v1/stream"


def test_deployed_brain_gets_one_session_per_call():
    """The deployed Hermes api_server merges header-less calls that open with the same words."""
    env = _agent_environment()
    assert env["AGENT_LLM_SESSION_HEADER"] == "${AGENT_LLM_SESSION_HEADER:-X-Hermes-Session-Id}"


def test_deployed_voices_are_overridable_with_the_chosen_defaults():
    env = _agent_environment()
    assert env["AGENT_VOICE_EN"] == "${AGENT_VOICE_EN:-bf_isabella}"
    assert env["AGENT_VOICE_PT"] == "${AGENT_VOICE_PT:-pf_dora}"


def test_every_agent_asr_setting_reaches_the_container():
    """A setting with no compose line is silently stuck at its default in the deploy."""
    env = _agent_environment()
    missing = sorted(n for n in Settings.model_fields if n.startswith("AGENT_ASR_") and n not in env)
    assert not missing, f"not forwarded by compose/deploy/agent.yml: {missing}"
    assert env["AGENT_ASR_PRIMARY_URL"] == "${AGENT_ASR_PRIMARY_URL:-}"  # empty = today's single batch STT


def test_the_deployed_brain_timeout_allows_a_tool_using_brain():
    # A tool-using agent brain can take ~20 s before its first words: 20 s cut it to the apology.
    assert _agent_environment()["AGENT_BRAIN_TIMEOUT_S"] == "${AGENT_BRAIN_TIMEOUT_S:-45}"


def test_the_deploy_retires_the_ticks_and_delays_the_ack():
    """The deployed brain speaks its own preamble (~2.2 s): canned filler only covers a slower brain."""
    from core.settings import Settings

    env = _agent_environment()
    assert env["AGENT_ACK_AFTER_S"] == "${AGENT_ACK_AFTER_S:-2.5}"
    assert env["AGENT_TICKS"] == "${AGENT_TICKS:-false}"
    # Both are real settings, so the values reach the agent.
    assert {"AGENT_ACK_AFTER_S", "AGENT_TICKS"} <= set(Settings.model_fields)


def test_the_deploy_ticks_through_long_tool_runs():
    """Retired before the first words, the ticks stay on for a long tool run (an agent call)."""
    from core.settings import Settings

    env = _agent_environment()
    assert env["AGENT_TOOL_TICKS"] == "${AGENT_TOOL_TICKS:-true}"
    assert env["AGENT_TOOL_TICKS_DELAY_S"] == "${AGENT_TOOL_TICKS_DELAY_S:-2.0}"
    assert {"AGENT_TOOL_TICKS", "AGENT_TOOL_TICKS_DELAY_S"} <= set(Settings.model_fields)


def test_hosted_speech_key_passes_through_and_defaults_empty():
    # Empty by default: nothing hosted is called unless the deployment sets a key.
    assert "AGENT_OPENROUTER_API_KEY" in Settings.model_fields
    assert _agent_environment()["AGENT_OPENROUTER_API_KEY"] == "${AGENT_OPENROUTER_API_KEY:-}"


def test_hosted_speech_key_is_secret_in_settings_dumps():
    from pydantic import SecretStr

    s = Settings(AGENT_OPENROUTER_API_KEY=SecretStr("sk-test-123"))
    assert "sk-test-123" not in repr(s) and "sk-test-123" not in str(s.model_dump())
    assert s.AGENT_OPENROUTER_API_KEY.get_secret_value() == "sk-test-123"


def test_turn_and_barge_in_settings_pass_through_with_their_defaults():
    env = _agent_environment()
    for name in (
        "AGENT_MIN_ENDPOINTING_DELAY_S",
        "AGENT_MAX_ENDPOINTING_DELAY_S",
        "AGENT_MAX_USER_TURN_S",
        "AGENT_INTERRUPT_MIN_DURATION_S",
        "AGENT_INTERRUPT_MIN_WORDS",
        "AGENT_RESUME_FALSE_INTERRUPTION",
        "AGENT_FALSE_INTERRUPTION_TIMEOUT_S",
    ):
        assert name in Settings.model_fields, name
        value = env[name]
        assert value.startswith("${" + name + ":-"), value
        default = value[len(name) + 4 : -1]
        # the compose default must parse to the setting's own default
        field = Settings.model_fields[name]
        assert field.annotation(default if field.annotation is not bool else default == "true") == field.default


def test_audio_brain_settings_pass_through_with_the_settings_own_defaults():
    env = _agent_environment()
    names = (
        "AGENT_BRAIN_INNER",
        "AGENT_AUDIO_MODEL",
        "AGENT_AUDIO_VOICE",
        "AGENT_AUDIO_TIMEOUT_S",
        "AGENT_AUDIO_PERSONA",
        "AGENT_AUDIO_PERSONA_TTL_S",
        "AGENT_OPENROUTER_BASE_URL",
    )
    for name in names:
        assert name in Settings.model_fields, name
        value = env[name]
        assert value.startswith("${" + name + ":-") and value.endswith("}"), value
        default = value[len(name) + 4 : -1]
        field = Settings.model_fields[name]
        assert field.annotation(default) == field.default, name
    # every audio setting is forwarded, whatever it is called
    audio = {n for n in Settings.model_fields if n.startswith("AGENT_AUDIO_")}
    assert audio <= set(env)


def test_hosted_speech_provider_settings_pass_through_with_their_defaults():
    env = _agent_environment()
    for name in (
        "AGENT_OPENROUTER_BASE_URL",
        "AGENT_STT_PROVIDER",
        "AGENT_STT_MODEL",
        "AGENT_TTS_PROVIDER",
        "AGENT_TTS_MODEL",
    ):
        assert name in Settings.model_fields, name
        assert env[name] == "${" + name + ":-" + Settings.model_fields[name].default + "}", name


def test_caller_sessions_are_forwarded_and_kept_on_a_volume():
    env = _agent_environment()
    forwarded = {name for name in Settings.model_fields if name.startswith(("AGENT_SESSION_", "AGENT_CALLER_TOKEN"))}
    assert forwarded | {"AGENT_ASSISTANT_NAME"} <= set(env)
    assert env["AGENT_CALLER_TOKEN"] == "${AGENT_CALLER_TOKEN:-}"
    compose = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))
    state_dir = env["AGENT_SESSION_STATE_FILE"].rsplit("/", 1)[0]
    assert f"agent-state:{state_dir}" in compose["services"]["agent"]["volumes"]
    assert "agent-state" in compose["volumes"]
    # a new named volume takes its owner from the image: without this the agent cannot write it
    dockerfile = (COMPOSE.parents[2] / "Dockerfile").read_text(encoding="utf-8")
    assert f"install -d -o voicestack -g voicestack {state_dir}" in dockerfile
