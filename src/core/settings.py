from __future__ import annotations

import os
from functools import lru_cache

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Central application configuration.

    All values can be overridden via environment variables (or a .env file at project root).
    """

    # General project information
    PROJECT_NAME: str = "Not Yet a Service to Share"

    # API versioning
    API_V1_STR: str = ""

    # -------------------
    # App / HTTP server
    # -------------------
    ENV: str = Field(default="dev", description="Environment name (dev|staging|prod)")
    DEBUG: bool = Field(default=False, description="Enable debug mode (detailed error responses)")
    LOG_LEVEL: str = Field(default="INFO", description="Logging level")
    HOST: str = Field(default="0.0.0.0", description="Bind address")

    # ASR HTTP
    ASR_PORT: int = Field(default=5001)
    # TTS HTTP
    TTS_PORT: int = Field(default=5002)

    # CORS
    CORS_ORIGINS: str = Field(default="", description="Comma-separated origins")

    # -------------
    # ASR settings
    # -------------
    ASR_LOG_NAME: str = Field(default="asr.app", description="Python Logger name for the ASR Service.")
    ASR_ENGINE: str = Field(default="fasterwhisper", description="fasterwhisper|whisper")
    ASR_DEVICE: str = Field(default="cpu", description="cpu|cuda|auto")
    ASR_MODEL: str = Field(default="base", description="Faster-Whisper model.")
    ASR_MODEL_REVISION: str | None = Field(
        default=None,
        description=(
            "Hugging Face commit of the model repo to download (a 40-character sha pins the exact weights). "
            "Empty = the repo's current main."
        ),
    )
    ASR_MODEL_LOCATION: str | None = Field(default=None, description="Location where to store the downloaded models.")
    ASR_CPU_THREADS: int = Field(default=8, description="Whisper Threads Number (CPU Threads)")
    ASR_NUM_OF_WORKERS: int = Field(default=1, description="Number of ASR Workers (Max Concurrency on ASR)")
    ASR_COMPUTE_TYPE: str = Field(default="int8", description="int8|int8_float16|float16|float32")
    ASR_CACHE_ENABLED: bool = Field(default=True, description="Whether to use or not in memory cache")
    ASR_CACHE_MAX_ITEMS: int = Field(default=64, description="Number of transcription to keep in memory")
    ASR_VAD_ENABLED: bool = Field(default=True)
    ASR_TRANSCRIBE_LANG: str | None = Field(default=None, description="Force language to use while transcribing.")
    ASR_LANGUAGES: str = Field(
        default="",
        description="ISO codes language detection may answer with, e.g. en,pt; blank = any (faster-whisper only)",
    )
    ASR_TRANSCRIBE_BEAM_SIZE: int = Field(
        default=5, description="Width of beam search (number of hypotheses tracked during decoding)"
    )
    ASR_TRANSCRIBE_TEMPERATURE: float = Field(
        default=0.0, description="Sampling temperature controlling output randomness"
    )
    ASR_TRANSCRIBE_BEST_OF: int = Field(
        default=1, description="Number of parallel sampling candidates when beam_size == 1"
    )
    ASR_TRANSCRIBE_HOTWORDS: str | None = Field(
        default=None,
        description=(
            "Words the speaker is likely to say (names, products), e.g. 'Ana, Jellyfin, NAS'. faster-whisper "
            "prepends them to every decoding window as a prompt, which biases recognition toward them. "
            "Empty = off. Only the first ~223 tokens count; put the most important words first."
        ),
    )

    # Streaming ASR (WebSocket /v1/stream). Off by default; needs the "stream" extra
    # (transformers + torch). The model loads on the first stream connection.
    ASR_STREAM_ENABLED: bool = Field(default=False, description="Enable the /v1/stream WebSocket endpoint")
    ASR_STREAM_MODEL: str = Field(
        default="nvidia/nemotron-3.5-asr-streaming-0.6b", description="Hugging Face id of the streaming model"
    )
    ASR_STREAM_LOOKAHEAD: int = Field(
        default=6,
        description="Lookahead tokens: 0|3|6|13 (6 = 560 ms chunks; measured best RTF and WER under TTS load)",
    )
    ASR_STREAM_DTYPE: str = Field(
        default="float32",
        description="float32|bfloat16 (bfloat16 only pays off with native CPU bf16 or a GPU)",
    )
    ASR_STREAM_THREADS: int = Field(
        default=4, description="torch CPU threads for streaming (4 beat 6 and 8 when sharing the CPU with TTS)"
    )
    ASR_STREAM_WARMUP: bool = Field(
        default=False,
        description="Load the streaming model at startup (in the background) instead of on the first connection",
    )
    ASR_STREAM_MAX_SESSIONS: int = Field(
        default=2,
        description="Concurrent streams per process; more get 'busy' (sessions share the weights, so this bounds CPU)",
    )
    ASR_STREAM_LANGUAGES: str = Field(
        default="en,pt", description="ISO 639-1 codes the text language fallback may answer with"
    )

    # ASR Resource Management
    ASR_IDLE_TIMEOUT_MINUTES: int = Field(
        default=60, description="Unload ASR model after N minutes of inactivity (0 = disabled)"
    )
    ASR_MAX_CONCURRENT_REQUESTS: int = Field(
        default=2, description="Maximum number of concurrent ASR inference requests"
    )

    # -------------
    # TTS settings
    # -------------
    TTS_LOG_NAME: str = Field(default="tts.app", description="Python Logger name for the TTS Service.")
    TTS_ENGINE: str = Field(
        default="kokoro",
        description="TTS engine to boot: kokoro (default, ONNX on CPU) or coqui (XTTS-v2; aliases xtts, xtts-2).",
    )
    TTS_DEVICE: str = Field(default="cpu", description="cuda|cpu|mps")
    TTS_MODEL: str = Field(default="tts_models/multilingual/multi-dataset/xtts_v2")
    TTS_VOICES_DIR: str = Field(default="voices")
    TTS_SAMPLE_RATE: int = Field(default=24000)
    TTS_MP3_BITRATE: str = Field(
        default="128k",
        pattern=r"^[1-9][0-9]{1,2}k$",
        description="MP3 output bitrate (e.g. 96k, 128k). ffmpeg's default for 24 kHz mono is a muffled 32k.",
    )

    TTS_MAX_CHARS: int = Field(default=180)
    TTS_MIN_CHARS: int = Field(default=70)
    TTS_RETRY_STEPS: int = Field(default=2)

    TTS_DEFAULT_LANG: str = Field(default="en")
    TTS_AUTO_LANG: bool = Field(default=True)
    TTS_LANG_HINT: str | None = Field(default=None)
    TTS_FORCE_LANG: str | None = Field(default=None)

    # Coqui/XTTS engine (TTS_ENGINE=coqui): the speaker a request for "default" gets.
    TTS_XTTS_DEFAULT_VOICE: str = Field(
        default="Claribel Dervla", description="XTTS speaker used when a request asks for 'default'."
    )

    # Kokoro engine (TTS_ENGINE=kokoro). TTS_MODEL and TTS_DEVICE are Coqui settings and are ignored here.
    TTS_KOKORO_MODEL_PATH: str = Field(
        default="/app/models/kokoro/kokoro-v1.0.onnx", description="Path to the Kokoro ONNX model file."
    )
    TTS_KOKORO_VOICES_PATH: str = Field(
        default="/app/models/kokoro/voices-v1.0.bin", description="Path to the Kokoro voices archive."
    )
    TTS_KOKORO_DEFAULT_VOICE: str = Field(
        default="af_heart", description="Voice used when a request asks for 'default'."
    )
    TTS_KOKORO_THREADS: int = Field(
        default=0, description="ONNX Runtime intra-op threads for Kokoro (0 = runtime default, all cores)."
    )
    TTS_KOKORO_DEVICE: str = Field(
        default="cpu",
        description="cpu|cuda|auto: ONNX Runtime provider for Kokoro. cuda needs the onnxruntime-gpu (CUDA) image.",
    )

    # TTS Resource Management
    TTS_IDLE_TIMEOUT_MINUTES: int = Field(
        default=60, description="Unload TTS model after N minutes of inactivity (0 = disabled)"
    )
    TTS_MAX_CONCURRENT_REQUESTS: int = Field(
        default=2, description="Maximum number of concurrent TTS synthesis requests"
    )
    TTS_QUEUE_MAX: int = Field(
        default=0,
        ge=0,
        description=(
            "Requests allowed to wait, first come first served, for a busy TTS slot (0 = refuse with 429 at once)"
        ),
    )
    TTS_QUEUE_TIMEOUT_S: float = Field(
        default=60.0, gt=0, description="Longest wait for a TTS slot before refusing with 429"
    )

    # -------------
    # Resource Safeguards (applies to both ASR and TTS)
    # -------------
    MAX_UPLOAD_SIZE_MB: int = Field(default=100, description="Maximum file upload size in MB")
    MEMORY_THRESHOLD_PERCENT: int = Field(
        default=90,
        description=(
            "Reject requests when RAM usage exceeds this percentage: of the container's"
            " cgroup memory limit when one is set, otherwise of host RAM"
        ),
    )
    SWAP_THRESHOLD_PERCENT: int = Field(
        default=80, description="Reject requests when swap usage exceeds this percentage"
    )

    # ----------------------------------------------------------------
    # Gateway (voice-gateway): turns an utterance into a spoken reply
    # ----------------------------------------------------------------
    # The gateway is a THIN ORCHESTRATOR. It owns no model and holds no state
    # beyond one in-flight exchange: it calls the ASR and TTS services over
    # HTTP and reaches the agent over NATS. That is why the URLs below are
    # configuration rather than an import.
    GATEWAY_LOG_NAME: str = Field(default="gateway.app", description="Python logger name for the gateway service.")
    GATEWAY_PORT: int = Field(default=5003)

    GATEWAY_ASR_URL: str = Field(default="http://localhost:5001", description="Base URL of the ASR service.")
    GATEWAY_TTS_URL: str = Field(default="http://localhost:5002", description="Base URL of the TTS service.")

    # Which agent an utterance is routed to, and as whom.
    GATEWAY_AGENT: str = Field(default="assistant", description="Peer agent that answers utterances.")
    GATEWAY_SELF_NAME: str = Field(
        default="voice-gateway",
        description="Our own name on the bus. NATS ACLs allow publishing only under agents.<self>.>, "
        "so a mismatch here is a silent publish rejection, not an error.",
    )
    GATEWAY_NATS_URL: str = Field(default="nats://localhost:4222", description="NATS server URL.")
    GATEWAY_NATS_TOPIC: str = Field(default="voice", description="Topic segment of the DM subject.")
    GATEWAY_NATS_INBOX_PREFIX: str = Field(
        default="",
        description="Prefix for NATS reply inboxes. Empty: _INBOX.<user> from the user in "
        "GATEWAY_NATS_URL, or the nats-py default when the URL has no user.",
    )

    # An agent doing real work (tool calls, searches) is the slow part of an
    # exchange, not ASR. Measured ASR RTF is 0.006-0.020, so a 10 s utterance
    # transcribes in ~0.1 s.
    GATEWAY_AGENT_TIMEOUT_S: float = Field(
        default=60.0, description="How long to wait for the agent's reply before speaking a timeout message."
    )
    GATEWAY_ASR_TIMEOUT_S: float = Field(default=120.0)
    GATEWAY_TTS_TIMEOUT_S: float = Field(default=300.0)

    # The voice the gateway speaks in. Defaults to a STOCK speaker on purpose:
    # cloned voices of real people are private, and a default must never leak
    # one by accident.
    GATEWAY_VOICE: str = Field(
        default="default",
        description="Voice id used for spoken replies. 'default' is the TTS engine's own default voice, "
        "so switching TTS_ENGINE does not also require changing this.",
    )
    GATEWAY_AUDIO_FORMAT: str = Field(default="opus", description="Output format for spoken replies.")
    GATEWAY_LANGUAGE: str | None = Field(default=None, description="Force a language; None auto-detects.")

    # Spoken canned responses. Failure must be AUDIBLE: a caller who hears
    # nothing cannot tell a crash from a pause.
    GATEWAY_MSG_NO_SPEECH: str = Field(default="Sorry, I did not catch that. Could you say it again?")
    GATEWAY_MSG_AGENT_TIMEOUT: str = Field(default="Sorry, that is taking too long. Please try again in a moment.")
    GATEWAY_MSG_AGENT_ERROR: str = Field(default="Sorry, I could not reach the assistant right now.")

    # Below this many characters a transcript is treated as noise rather than
    # speech, and the agent is never asked about it.
    GATEWAY_MIN_TRANSCRIPT_CHARS: int = Field(default=2)

    # ----------------------------------------------------------------
    # Agent (SERVICE_MODE=agent): a live, interruptible voice call
    # ----------------------------------------------------------------
    # Like the gateway, it holds no speech model: ASR and TTS are this
    # project's own services over HTTP, and the "brain" is pluggable -- any
    # OpenAI-compatible chat endpoint, or an agent on a NATS bus. Media goes
    # through a LiveKit server; the brain only ever sees text.
    AGENT_WEB_PORT: int = Field(default=5004, description="Port of the built-in call page, token, health, metrics.")
    AGENT_ASR_URL: str = Field(default="http://localhost:5001", description="Base URL of the ASR service.")
    AGENT_TTS_URL: str = Field(default="http://localhost:5002", description="Base URL of the TTS service.")
    # A second batch ASR tried FIRST, typically a GPU service with a bigger
    # model. AGENT_ASR_URL then becomes its fallback for the same audio.
    AGENT_ASR_PRIMARY_URL: str = Field(
        default="",
        description="Batch ASR tried first; AGENT_ASR_URL becomes its fallback. Empty = only AGENT_ASR_URL.",
    )
    AGENT_ASR_PRIMARY_TIMEOUT_S: float = Field(
        default=3.0, description="Seconds to wait for the primary ASR before sending the audio to the fallback."
    )
    AGENT_ASR_PRIMARY_COOLDOWN_S: float = Field(
        default=30.0, description="After a primary ASR failure, skip it for this long (the fallback answers)."
    )
    # How the caller's speech reaches ASR. batch: one HTTP request per VAD
    # segment. stream: the ASR /v1/stream WebSocket, partials while they speak;
    # falls back to batch for the call when the stream refuses or fails.
    AGENT_STT_MODE: str = Field(default="batch", description="batch | stream")
    AGENT_ASR_STREAM_URL: str = Field(
        default="", description="ASR streaming WebSocket URL. Empty = AGENT_ASR_URL as ws(s)://.../v1/stream."
    )
    AGENT_ASR_STREAM_FINAL_TIMEOUT_S: float = Field(
        default=2.0,
        description="A stream that sends no final this long after a flush, or blocks a send this long, has "
        "stalled: the call falls back to batch.",
    )

    LIVEKIT_URL: str = Field(default="ws://localhost:7880", description="LiveKit server URL the worker connects to.")
    LIVEKIT_API_KEY: str = Field(default="", description="LiveKit API key (worker registration and call tokens).")
    LIVEKIT_API_SECRET: str = Field(default="", description="LiveKit API secret.")
    AGENT_PUBLIC_LIVEKIT_URL: str = Field(
        default="", description="wss:// URL the browser uses to reach LiveKit. Empty = same host as the page."
    )
    AGENT_CALLER_IDENTITY: str = Field(default="caller", description="Participant identity in call tokens.")
    AGENT_TOKEN_TTL_MIN: int = Field(default=60, description="Lifetime of a call token, in minutes.")

    AGENT_CALL_TOKEN: str = Field(
        default="", description="Bearer token for POST /v1/calls. Empty = outbound calls disabled."
    )
    AGENT_CALL_TRUNK_NAME: str = Field(default="asterisk-out", description="Name of the LiveKit outbound SIP trunk.")
    AGENT_CALL_TO: str = Field(default="", description="SIP user the trunk dials; the request cannot choose it.")
    AGENT_CALL_RING_TIMEOUT_S: int = Field(default=40, description="Outbound call ring timeout, in seconds.")
    AGENT_CALL_MAX_DURATION_S: int = Field(default=1800, description="Maximum outbound call duration, in seconds.")
    AGENT_CALL_QUIET_HOURS: str = Field(default="", description="HH:MM-HH:MM, empty = no quiet-hours window.")
    AGENT_CALL_TIMEZONE: str = Field(default="UTC", description="Timezone used for the quiet-hours window.")
    AGENT_CALL_MAX_PER_DAY: int = Field(default=3, description="Maximum outbound attempts in a rolling 24-hour period.")
    AGENT_CALL_MIN_INTERVAL_MIN: int = Field(default=30, description="Minimum minutes between outbound attempts.")
    # The opening of an outbound call is generated while the phone rings and spoken
    # whole on answer. If the brain is not ready this long after the answer, a fixed
    # line from the template below is spoken instead.
    AGENT_CALL_OPENING_WAIT_S: float = Field(
        default=1.5, description="Seconds after answer to wait for the generated opening before the fallback."
    )
    AGENT_CALL_OPENING_FALLBACK: str = Field(
        default="",
        description="Fallback opening; {reason} and {name} are filled in. Empty = built-in line.",
    )
    # Hosted speech models (OpenRouter): the audio brain, hosted STT/TTS
    # (AGENT_*_PROVIDER=openrouter) and scripts/bench_audio.py. Never logged.
    AGENT_OPENROUTER_API_KEY: SecretStr = Field(
        default=SecretStr(""), description="OpenRouter API key for hosted speech models."
    )
    AGENT_OPENROUTER_BASE_URL: str = Field(
        default="https://openrouter.ai/api/v1", description="OpenRouter API base URL (the key is sent there)."
    )
    # AGENT_BRAIN=audio: a talking model speaks, the regular brain (AGENT_BRAIN_INNER)
    # answers whatever needs tools, memory or knowledge (voice_agent/audio_brain.py).
    AGENT_AUDIO_MODEL: str = Field(default="openai/gpt-audio-mini", description="Talking model for AGENT_BRAIN=audio.")
    AGENT_AUDIO_VOICE: str = Field(
        default="alloy",
        description=(
            "Voice the talking model speaks with, and the greeting, fillers and apology are rendered in. "
            "Accepted by gpt-audio-mini on OpenRouter: alloy, shimmer, coral, marin, sage, nova."
        ),
    )
    AGENT_AUDIO_ASK_TIMEOUT_S: float = Field(
        default=45.0,
        description="How long ask_assistant waits for the inner brain (AGENT_BRAIN_TIMEOUT_S bounds normal turns).",
    )
    AGENT_AUDIO_MISSED_TTL_S: float = Field(
        default=86400.0,
        description=(
            "A late answer the caller never heard (the call ended first) is told at the start of their next call "
            "within this many seconds. Kept in memory per caller phone number. 0 = never."
        ),
    )
    AGENT_AUDIO_MISSED_CALLERS: str = Field(
        default="",
        description=(
            "Comma-separated SIP callers (<inbound trunk id>/<number>, as the call-start missed_answers log line "
            "shows them) whose missed answers are kept and told on their next call. Empty = nobody."
        ),
    )
    AGENT_AUDIO_SELF_MODEL: str = Field(
        default="",
        description=(
            "Who is who, appended to the talking model's persona: what it is, what ask_assistant reaches, and the "
            "other agents the caller may name. Empty = none."
        ),
    )
    AGENT_AUDIO_ASK_BACKGROUND_S: float = Field(
        default=240.0,
        description=(
            "An ask_assistant request still running at AGENT_AUDIO_ASK_TIMEOUT_S keeps running in the background "
            "until this many seconds after it started, and its answer is told when it lands. "
            "0 (or not above the ask timeout) = no background: the timeout is the apology."
        ),
    )
    AGENT_AUDIO_PROGRESS_EVERY_S: float = Field(
        default=8.0, description="While ask_assistant waits, repeat the progress line this often. 0 = once."
    )
    AGENT_AUDIO_ASK_MAX_TOKENS: int = Field(
        default=800,
        description="Token cap of the inner brain's answer to ask_assistant (AGENT_LLM_MAX_TOKENS elsewhere).",
    )
    AGENT_AUDIO_TIMEOUT_S: float = Field(
        default=5.0,
        description="Wait this long for the talking model's first audio before answering with the text brain.",
    )
    AGENT_AUDIO_PERSONA: str = Field(
        default="You are a friendly, helpful voice assistant on a phone call. Be warm, natural and to the point.",
        description="Talking model persona until the inner brain has written its own (or if it cannot).",
    )
    AGENT_AUDIO_PERSONA_TTL_S: float = Field(
        default=21600.0, description="Ask the inner brain for a fresh persona this often, in seconds."
    )
    # Noise suppression on the caller's audio, before VAD and STT (voice_agent/denoise.py).
    AGENT_NOISE_FILTER: str = Field(default="off", description="off | deepfilter (DeepFilterNet 3, CPU).")
    AGENT_NOISE_FILTER_LIB: str = Field(
        default="/app/lib/libdeep_filter_ladspa.so", description="Path of the DeepFilterNet LADSPA library."
    )
    AGENT_NOISE_FILTER_INPUT_GAIN_DB: float = Field(
        default=0.0,
        ge=-24.0,
        le=12.0,
        description="Gain applied to the caller's audio before the filter (negative if the input clips), in dB.",
    )
    AGENT_NOISE_FILTER_ATTENUATION_DB: float = Field(
        default=100.0, description="How far the filter may push noise down, in dB (100 = no limit)."
    )
    # Hosted speech-to-text / text-to-speech through OpenRouter (OpenAI-compatible
    # /audio/transcriptions and /audio/speech), selectable per deployment. "local" keeps
    # this project's own ASR and TTS services. Hosted STT is batch per VAD segment, with
    # the local ASR as its fallback; hosted TTS uses AGENT_VOICE_EN for every language,
    # which must then name a voice the hosted model offers.
    AGENT_STT_PROVIDER: str = Field(default="local", description="local | openrouter")
    AGENT_STT_MODEL: str = Field(default="deepgram/nova-3", description="Hosted STT model (openrouter provider).")
    AGENT_STT_KEYTERMS: str = Field(
        default="",
        description="Comma-separated terms the hosted STT should favour (names, jargon). Only some models accept them.",
    )
    AGENT_TTS_PROVIDER: str = Field(default="local", description="local | openrouter")
    AGENT_TTS_MODEL: str = Field(default="deepgram/aura-2", description="Hosted TTS model (openrouter provider).")
    AGENT_CALL_CALLER_NAME: str = Field(
        default="", description="Who is calling, named by the built-in fallback opening. Empty = not named."
    )

    # Which brain answers. openai = an OpenAI-compatible /chat/completions
    # endpoint; nats = a peer agent over NATS request/reply (text only).
    AGENT_BRAIN: str = Field(default="openai", description="openai | nats | audio")
    AGENT_BRAIN_INNER: str = Field(
        default="openai",
        description="The text brain behind AGENT_BRAIN=audio (openai | nats): it answers ask_assistant.",
    )
    AGENT_BRAIN_TIMEOUT_S: float = Field(
        default=20.0, description="How long to wait for the first words of a reply before apologising."
    )
    AGENT_LLM_URL: str = Field(default="http://localhost:8080/v1", description="OpenAI-compatible base URL.")
    AGENT_LLM_MODEL: str = Field(default="default", description="Model name sent to the OpenAI-compatible endpoint.")
    AGENT_LLM_API_KEY: str = Field(default="unused", description="API key for the OpenAI-compatible endpoint.")
    AGENT_LLM_MAX_TOKENS: int = Field(default=300, description="Token cap of one openai-brain reply.")
    AGENT_LLM_EXTRA_BODY: str = Field(
        default="", description='JSON merged into each request, e.g. {"chat_template_kwargs":{"enable_thinking":false}}'
    )
    AGENT_LLM_SESSION_HEADER: str = Field(
        default="",
        description=(
            "Header that carries a per-call session id (voice-<call id>), for endpoints that keep their own"
            " conversation per session, e.g. X-Hermes-Session-Id for a Hermes api_server. Empty = not sent."
        ),
    )
    # One session per VERIFIED caller instead of per call (voice_agent/sessions.py).
    AGENT_SESSION_TTL_S: float = Field(
        default=43200.0,
        description=(
            "A verified caller's session (AGENT_LLM_SESSION_HEADER) is continued by their next call until it has "
            "been idle this many seconds. 0 = one session per call."
        ),
    )
    AGENT_SESSION_MAX_REQUESTS: int = Field(
        default=30,
        description="Replace a caller's session after this many turns that asked it something, and say so. 0 = no cap.",
    )
    AGENT_SESSION_STATE_FILE: str = Field(
        default="", description="Where caller sessions are kept across restarts. Empty = in memory only."
    )
    AGENT_SESSION_RESET_PHRASES: str = Field(
        default="new session|clear session|start a new session|nova sessão|limpar sessão",
        description="'|'-separated. An utterance that is one of these starts a new session.",
    )
    AGENT_ASSISTANT_NAME: str = Field(
        default="", description="What callers call the assistant: ignored around a reset phrase."
    )
    AGENT_MSG_SESSION_RESET: str = Field(default="Okay, starting a new session.")
    AGENT_MSG_SESSION_RESET_PT: str = Field(default="Certo, começando uma conversa nova.")
    AGENT_MSG_SESSION_FRESH: str = Field(default="Just so you know, I'm starting a fresh conversation.")
    AGENT_MSG_SESSION_FRESH_PT: str = Field(default="Só pra avisar, vou começar uma conversa nova.")
    AGENT_CALLER_TOKEN: SecretStr = Field(
        default=SecretStr(""),
        description=(
            "Bearer token that lets a client of /token (a telephony bridge that has authenticated its caller) name "
            "that caller in an X-Voice-Caller header. Empty = nobody can."
        ),
    )
    AGENT_SYSTEM_PROMPT: str = Field(
        default=(
            "You are a friendly voice assistant on a live call. Answer in one to three short, natural spoken "
            "sentences. No markdown, no lists, no emojis. Always reply in the same language the user just spoke. "
            "If you are interrupted, just continue the conversation naturally."
        ),
        description="System prompt for the openai brain.",
    )
    AGENT_NATS_URL: str = Field(default="nats://localhost:4222", description="NATS server URL for the nats brain.")
    AGENT_SELF_NAME: str = Field(default="voice-agent", description="Our identity on the bus.")
    AGENT_PEER: str = Field(default="assistant", description="Peer agent that answers, for the nats brain.")
    AGENT_NATS_TOPIC: str = Field(default="voice", description="Topic segment of the DM subject.")
    AGENT_NATS_INBOX_PREFIX: str = Field(
        default="",
        description="Prefix for NATS reply inboxes. Empty: _INBOX.<user> from the user in "
        "AGENT_NATS_URL, or the nats-py default when the URL has no user.",
    )

    # Voices: stock speakers only. Switched per turn on the language ASR detects.
    AGENT_VOICE_EN: str = Field(default="af_heart", description="Voice for English replies.")
    AGENT_VOICE_PT: str = Field(default="pf_dora", description="Voice for Portuguese replies.")

    # Turn taking. A caller in a noisy room (TV, radio, a car) never goes
    # silent, so the turn length is capped or the agent would wait forever.
    AGENT_IDLE_RUNNERS: int = Field(
        default=2,
        description=(
            "Calls the worker admits arriving at the same instant (LiveKit's per-job load estimate is"
            " load_threshold / this; a refused job is never retried). Match ASR_STREAM_MAX_SESSIONS."
        ),
    )
    AGENT_MIN_ENDPOINTING_DELAY_S: float = Field(default=0.5, description="Silence that ends a turn.")
    AGENT_MAX_ENDPOINTING_DELAY_S: float = Field(default=3.0, description="Upper bound on that wait.")
    AGENT_MAX_USER_TURN_S: float = Field(default=20.0, description="A turn ends after this long even without silence.")
    # Barge-in gating: what counts as the caller interrupting the agent. Defaults match
    # LiveKit's. A noisy room usually wants a longer minimum and a word count (STT-based;
    # streaming STT gates on interim words, batch STT only at the final transcript).
    AGENT_INTERRUPT_MIN_DURATION_S: float = Field(
        default=0.5, ge=0, description="Speech must last this long before it can interrupt the agent."
    )
    AGENT_INTERRUPT_MIN_WORDS: int = Field(
        default=0,
        ge=0,
        description=(
            "Words the caller must have said before it interrupts. 0 = no word gate. Caution: while the agent is"
            " speaking or thinking, a whole turn shorter than this (a lone 'yes' or 'stop') is discarded."
        ),
    )
    AGENT_RESUME_FALSE_INTERRUPTION: bool = Field(
        default=True, description="Pause on a possible interruption and resume if it was not one."
    )
    AGENT_FALSE_INTERRUPTION_TIMEOUT_S: float = Field(
        default=2.0, gt=0, description="Silence after a possible interruption before the agent resumes."
    )
    # Speculative replies before the turn is final. Applies to the openai brain
    # only: a NATS peer would receive every discarded speculative turn.
    AGENT_PREEMPTIVE_GENERATION: bool = Field(
        default=False, description="Start the reply before the turn is final (openai brain only)."
    )

    # Spoken lines. Failure must be audible.
    AGENT_GREETING: str = Field(default="Hi, I'm listening.", description="Spoken when a call starts. Empty = none.")
    # While the brain has said nothing yet: a short acknowledgement first, then a
    # thinking line if the wait gets long (voice_agent/fillers.py). 0 = off.
    AGENT_ACK_AFTER_S: float = Field(
        default=0.4, description="Say a short acknowledgement if the brain has said nothing after this long. 0 = off."
    )
    AGENT_ACKS_EN: str = Field(default="Okay.|Sure.|Alright.|Got it.", description="English acks, '|'-separated.")
    AGENT_ACKS_PT: str = Field(default="Tá.|Certo.|Beleza.|Ok.", description="Portuguese acks, '|'-separated.")
    AGENT_FILLER_AFTER_S: float = Field(
        default=6.0, description="Say the thinking line if the brain has still said nothing after this long. 0 = off."
    )
    # Soft "loading" ticks on the background audio track between the ack and the
    # brain's first words (voice_agent/ticks.py).
    AGENT_TICKS: bool = Field(default=True, description="Play soft ticks while waiting after the acknowledgement.")
    AGENT_TICKS_DELAY_S: float = Field(default=0.8, description="Start the ticks this long after the ack is sent.")
    AGENT_TICKS_VOLUME: float = Field(default=0.25, description="Tick volume, 0.0-1.0.")
    AGENT_TICKS_INTERVAL_S: float = Field(default=0.45, description="Time between ticks.")
    AGENT_TICKS_MAX_TAIL_S: float = Field(
        default=2.0, description="After the brain's first words, stop the ticks this long later even if no audio came."
    )
    # The same ticks during a long tool run after the brain has spoken: from
    # shortly after the progress line until the brain's next words sound.
    AGENT_TOOL_TICKS: bool = Field(
        default=True, description="Play soft ticks during a long tool run, after the progress line."
    )
    AGENT_TOOL_TICKS_DELAY_S: float = Field(
        default=2.0, description="Start the tool-run ticks this long after the progress line, once it has been heard."
    )
    AGENT_MSG_FILLER: str = Field(default="Hmm, let me think.", description="Thinking line(s), '|'-separated.")
    AGENT_MSG_FILLER_PT: str = Field(default="Hum, deixa eu pensar.", description="Thinking line(s), '|'-separated.")
    # After the brain has started speaking, a tool run that leaves the caller in
    # silence gets one short line (tool activity comes from the brain's stream,
    # see voice_agent/brains.py ToolProgress). 0 = off.
    AGENT_PROGRESS_AFTER_S: float = Field(
        default=4.0, description="Say a progress line when a tool runs this long after the brain spoke. 0 = off."
    )
    AGENT_MSG_PROGRESS: str = Field(default="Still checking.|Almost there.", description="'|'-separated.")
    AGENT_MSG_PROGRESS_PT: str = Field(
        default="Ainda estou verificando.|Só mais um instante.", description="'|'-separated."
    )
    AGENT_MSG_APOLOGY: str = Field(default="Sorry, I can't reach my brain right now. Please try again in a moment.")
    AGENT_MSG_APOLOGY_PT: str = Field(
        default="Desculpa, não consegui pensar nisso agora. Tenta de novo daqui a pouco.",
        description="The apology for a Portuguese turn.",
    )

    @field_validator("AGENT_AUDIO_PROGRESS_EVERY_S")
    @classmethod
    def _progress_every_is_off_or_sane(cls, value: float) -> float:
        if value != 0 and value < 2:  # a progress line every second would talk over the caller's silence
            raise ValueError("AGENT_AUDIO_PROGRESS_EVERY_S must be 0 or at least 2")
        return value

    # Debug settings
    DEBUG_PRESERVE_FAILED_UPLOADS: bool = Field(
        default=False, description="Save failed audio uploads to /tmp for debugging"
    )
    DEBUG_PRESERVE_DIR: str = Field(default="/tmp/voice-stack-debug", description="Directory to save failed uploads")

    # Debugpy
    DEBUGPY_ENABLE: bool = Field(default=False)
    DEBUGPY_HOST: str = Field(default="0.0.0.0")
    DEBUGPY_PORT: int = Field(default=5678)
    DEBUGPY_WAIT_FOR_CLIENT: bool = Field(default=False)

    # -------------
    # Pydantic cfg
    # -------------
    model_config = SettingsConfigDict(
        env_file=os.path.join(os.path.dirname(__file__), "../../.env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Cached accessor so we don't parse .env multiple times.
    """
    return Settings()
