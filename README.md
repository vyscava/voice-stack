# Voice Stack

A self-hosted speech stack for homelabs — ASR (speech-to-text) and TTS (text-to-speech) as FastAPI microservices with OpenAI-compatible APIs, plus an optional gateway that turns the pair into a spoken conversation with an agent. One unified Docker image runs either service based on a single environment variable. Drop it next to Bazarr for automatic subtitles, plug it into Open WebUI for voice chat, or use it as a local replacement for cloud speech APIs.

**Key features:**

- OpenAI-compatible `/v1/audio/transcriptions` and `/v1/audio/speech` endpoints
- Bazarr-native subtitle endpoints (SRT, VTT, JSON, JSONL)
- Two TTS engines, picked at boot with `TTS_ENGINE`: **Kokoro** (default, fast on CPU) and **Coqui XTTS-v2** (voice cloning)
- One image runs ASR, TTS or the gateway via `SERVICE_MODE`; a slim CPU image (`:kokoro`) and a full image (`:xtts` / `:latest`)
- GPU images for NVIDIA (CUDA: ASR, XTTS and Kokoro) and AMD (ROCm: ASR and XTTS), built from `docker/`
- Voice cloning via Coqui XTTS-v2 (drop a .wav file, get a new voice)
- Built-in concurrency limits, memory guards, and idle model unloading
- A worked production deployment: per-service compose stacks deployed by CI

---

## Quick Start (Docker)

The fastest way to get running. Requires Docker; a GPU is optional.

### Build

Pick the image for your hardware. They all serve the same API (`:asr-cuda` serves ASR only).

```bash
git clone https://github.com/vyscava/voice-stack.git
cd voice-stack
docker build -t voice-stack:latest .                          # CPU, full: ASR + both TTS engines
docker build --target kokoro -t voice-stack:kokoro .          # CPU, slim: ASR + Kokoro + gateway
docker build -f docker/Dockerfile.cuda -t voice-stack:cuda .  # NVIDIA GPU (driver >= 580)
docker build -f docker/Dockerfile.rocm -t voice-stack:rocm .  # AMD GPU (ROCm 7)
docker build --target asr-cuda -t voice-stack:asr-cuda .      # NVIDIA GPU, ASR only, no torch (~3.5 GB)
```

| Image | Dockerfile | ASR (faster-whisper) | XTTS | Kokoro |
|---|---|---|---|---|
| `:kokoro` | `Dockerfile --target kokoro` | CPU | not included | CPU |
| `:latest` / `:xtts` | `Dockerfile` | CPU | CPU | CPU |
| `:cuda` | `docker/Dockerfile.cuda` | GPU | GPU | GPU (`TTS_KOKORO_DEVICE=cuda`) |
| `:rocm` | `docker/Dockerfile.rocm` | GPU | GPU | CPU, by design (no onnxruntime ROCm build) |
| `:asr-cuda` | `Dockerfile --target asr-cuda` | GPU (CUDA 12, `float16`) | not included | not included |

The GPU images default to the GPU (`ASR_DEVICE=cuda`, `TTS_DEVICE=cuda`; ROCm uses the
same `cuda` device name). This project's CI publishes `:asr-cuda` (batch ASR on an NVIDIA GPU);
build any other GPU image yourself as above. See
[`DOCKER_DEPLOYMENT.md`](DOCKER_DEPLOYMENT.md#gpu-support) for host setup, GPU targets
and what has been verified on real GPUs.

### Run Both Services

```bash
# ASR on port 5001
docker run -d --name voice-stack-asr \
  -p 5001:5001 \
  -e SERVICE_MODE=asr \
  -e ASR_MODEL=base \
  -e ASR_MODEL_LOCATION=/app/models \
  -v asr-models:/app/models \
  voice-stack:latest

# TTS on port 5002
docker run -d --name voice-stack-tts \
  -p 5002:5002 \
  -e SERVICE_MODE=tts \
  -v tts-models:/home/voicestack/.local/share/tts \
  voice-stack:latest
```

On a GPU, run the matching image and give the container the GPU:

```bash
# NVIDIA (NVIDIA Container Toolkit installed)
docker run -d --gpus all -p 5001:5001 -e SERVICE_MODE=asr \
  -e ASR_MODEL_LOCATION=/app/models -v asr-models:/app/models voice-stack:cuda

# AMD
docker run -d --device /dev/kfd --device /dev/dri --group-add video \
  --group-add "$(getent group render | cut -d: -f3)" -p 5001:5001 -e SERVICE_MODE=asr \
  -e ASR_MODEL_LOCATION=/app/models -v asr-models:/app/models voice-stack:rocm
```

### Verify

```bash
curl http://localhost:5001/health   # {"status":"ok"}
curl http://localhost:5002/health   # {"status":"ok"}
```

### Try It

```bash
# Transcribe audio
curl -X POST http://localhost:5001/v1/audio/transcriptions \
  -F "file=@sample.mp3" -F "model=base"

# Generate speech
curl -X POST http://localhost:5002/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input": "Hello from Voice Stack", "voice": "Claribel Dervla", "response_format": "mp3"}' \
  --output speech.mp3
```

---

## Deploy with Docker Compose

For running both services together locally:

```bash
docker-compose up -d        # Start ASR + TTS
docker-compose up -d tts    # Start TTS only
docker-compose logs -f      # View logs
docker-compose down         # Stop
```

The default `docker-compose.yml` runs on CPU. For a GPU, add the vendor override, which
builds the GPU image and passes the device through:

```bash
docker compose -f docker-compose.yml -f docker-compose.cuda.yml up -d --build   # NVIDIA
docker compose -f docker-compose.yml -f docker-compose.rocm.yml up -d --build   # AMD (set RENDER_GID in .env)
```

---

## Deploy as separate stacks

`compose/deploy/` holds a real production deployment: one compose stack
per service (`asr.yml`, `tts.yml`, `gateway.yml`), each pinned to an image by
`${VOICE_STACK_IMAGE}` and deployed by CI over an SSH docker context
(`.gitlab/ci/deploy.yml`). Any compose-aware tool (`docker compose -p`,
Portainer, a CI job) can run them the same way: set `VOICE_STACK_IMAGE` to your
own image and deploy ASR and TTS before the gateway, which joins their
networks.

They carry deployment-specific values (a private registry, tuning for a 4-core
host); see [compose/README.md](compose/README.md) for what to change. For a
single-host start, use the root `docker-compose.yml` instead.

---

## Install as Systemd Service (Bare Metal)

If you prefer running directly on the host without Docker:

```bash
cd /opt
git clone https://github.com/vyscava/voice-stack.git
cd voice-stack
sudo ./scripts/install_system_deps.sh

# Install one or both
sudo ./scripts/install-asr.sh
sudo ./scripts/install-tts.sh
```

Each script creates an isolated Python venv, installs PyTorch with CUDA detection, and registers a systemd service. See `scripts/SERVICE_INSTALLATION.md` for full details.

```bash
sudo systemctl status voice-stack-asr
sudo journalctl -u voice-stack-tts -f
```

---

## Configuration

All configuration is via environment variables.

For Docker Compose, copy the example file and edit it — `docker compose` reads
`.env` from the project directory automatically:

```bash
cp .env.example .env
```

[`.env.example`](.env.example) documents every setting with its real default.
Bare-metal/systemd installs use the per-service templates instead:

- **ASR**: [`scripts/.env.production.asr`](scripts/.env.production.asr)
- **TTS**: [`scripts/.env.production.tts`](scripts/.env.production.tts)

### Essential Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `SERVICE_MODE` | _(required)_ | `asr` or `tts` — selects which service the container runs |
| `ASR_DEVICE` / `TTS_DEVICE` | `cpu` (`cuda` in the GPU images) | `cuda` runs on the GPU, NVIDIA or AMD; needs a GPU image |
| `TTS_KOKORO_DEVICE` | `cpu` (`cuda` in the CUDA image) | `cpu`, `cuda` or `auto` for Kokoro's ONNX Runtime; `cuda` fails the start if the GPU is not used |
| `ASR_MODEL` | `base` | Whisper model: `tiny`, `base`, `small`, `medium`, `large-v3`, `large-v3-turbo`, or a Hugging Face repo id |
| `ASR_MODEL_REVISION` | _(empty)_ | Commit of the model repo to download; a 40-character sha pins the exact weights. Empty = the repo's current `main` |
| `ASR_ENGINE` | `fasterwhisper` | `fasterwhisper` (recommended) or `whisper` |
| `TTS_ENGINE` | `kokoro` | `kokoro` or `coqui` (aliases `xtts`, `xtts-2`); see [TTS Engines](#tts-engines) |
| `TTS_MODEL` | `tts_models/multilingual/multi-dataset/xtts_v2` | Coqui model ID (XTTS only) |
| `ASR_PORT` / `TTS_PORT` | `5001` / `5002` | Service ports |
| `LOG_LEVEL` | `info` | `debug`, `info`, `warning`, `error` |
| `ASR_VAD_ENABLED` | `true` | Voice Activity Detection (30-50% faster transcription) |
| `ASR_TRANSCRIBE_HOTWORDS` | _(empty)_ | Words the speakers are likely to say (names, product names), comma-separated, e.g. `Ana, Jellyfin, NAS`. faster-whisper prepends them to every decoding window, which biases recognition toward those spellings. Only the first ~223 tokens count, so list the most important words first. Measure with negatives (sound-alikes that must not become a listed word) before trusting a long list. faster-whisper engine only |
| `ASR_LANGUAGES` | _(empty)_ | Languages detection may answer with, as comma-separated ISO codes, e.g. `en,pt`. Whisper otherwise picks from about 100 languages and hears short turns ("obrigado", "valeu") as an unrelated one. A detection outside the list is replaced by the most probable listed language and the audio is decoded again in it; correctly detected turns cost nothing extra. A language the request asks for is never replaced. Replacements are counted in `asr_language_overrides_total{detected,chosen}`. Empty = any language. faster-whisper engine only |
| `TTS_VOICES_DIR` | `/app/voices` | Directory with .wav samples for voice cloning |

### Resource / Concurrency

| Variable | Default | Description |
|----------|---------|-------------|
| `ASR_MAX_CONCURRENT_REQUESTS` | `2` | Max simultaneous transcriptions |
| `TTS_MAX_CONCURRENT_REQUESTS` | `2` | Max simultaneous speech generations |
| `ASR_IDLE_TIMEOUT_MINUTES` | `60` | Unload model after inactivity (0 = never) |
| `MAX_UPLOAD_SIZE_MB` | `100` | Max audio file upload size |

---

## API Reference

Both services expose OpenAI-compatible endpoints, plus extras for Bazarr and monitoring.

### ASR Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/v1/audio/transcriptions` | Transcribe audio (OpenAI-compatible; `response_format`: `json`, `text`, `srt`, `vtt`, `verbose_json`) |
| `POST` | `/v1/audio/transcriptions/verbose` | Transcribe with segment metadata |
| `POST` | `/v1/audio/translations` | Translate audio to English (same `response_format` set as transcriptions) |
| `POST` | `/bazarr/asr` | Subtitle output (SRT, VTT, JSON, TXT, TSV, JSONL) |
| `POST` | `/bazarr/detect-language` | Detect spoken language |
| `GET` | `/v1/models` | List available models |
| `WS` | `/v1/stream` | Streaming transcription (optional, off by default; see below) |

### Streaming ASR (optional, experimental)

`/v1/stream` is a WebSocket that returns partial transcripts while you speak, backed by
[NVIDIA Nemotron 3.5 ASR streaming 0.6B](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b)
through Hugging Face Transformers. It is **off by default**: with `ASR_STREAM_ENABLED=false` the
endpoint accepts the socket, sends `{"type":"error","code":"disabled"}` and closes with code 1008.
Nothing else in the ASR service changes either way.

**Enabling it.** It needs the `stream` extra (`pip install -e '.[server,asr,stream]'`): `transformers`
(>= 5.13), `torch`, `librosa` and `lingua-language-detector`, plus `accelerate` off-CPU. The full
image (`:latest` / `:xtts`) installs it; the slim `:kokoro` image is torch-free by design, and the GPU
images do not carry it yet. The model (about 2.5 GB download) is fetched and
loaded on the first stream connection, or in the background at startup with `ASR_STREAM_WARMUP=true`;
mount a volume on the Hugging Face cache
(`HF_HOME`) to keep it across restarts.

| Variable | Default | Description |
|----------|---------|-------------|
| `ASR_STREAM_ENABLED` | `false` | Turn the endpoint on |
| `ASR_STREAM_MODEL` | `nvidia/nemotron-3.5-asr-streaming-0.6b` | Hugging Face model id |
| `ASR_STREAM_LOOKAHEAD` | `6` | `0`, `3`, `6` or `13` lookahead tokens. 6 = 560 ms chunks. On an 8-core CPU shared with Kokoro TTS under load, 6 measured RTF p95 0.30 and WER 1.5 % against 0.46 and 5.6 % for 3, and a lower flush-to-final latency (fewer chunks left to decode at the end). The cost is about 240 ms more latency on partials; use `3` if live captions matter more than the final. |
| `ASR_STREAM_DTYPE` | `float32` | `float32` or `bfloat16`. The checkpoint is float32. bf16 halves memory but is only fast with native bf16 (AVX512-BF16/AMX CPUs, or a GPU); on CPUs without it, it is slower than float32. |
| `ASR_STREAM_THREADS` | `4` | torch CPU threads. With TTS running on the same CPU, 4 threads measured RTF p95 0.46 against 0.54 for 6 and 0.56 for 8 (lookahead 3). |
| `ASR_STREAM_WARMUP` | `false` | Load the model at startup, in the background. The service is healthy and serves batch ASR meanwhile; a stream that connects before the load finishes waits for it. |
| `ASR_STREAM_LANGUAGES` | `en,pt` | ISO 639-1 codes the text language fallback may answer with (see `language_source` below). An unknown code fails at startup. |

`ASR_DEVICE=cpu` keeps the model on the CPU; any other value lets Transformers place it
(`device_map="auto"`).

**Protocol.** Up to `ASR_STREAM_MAX_SESSIONS` streams per process (default 2); one more connection gets
`{"type":"error","code":"busy"}` and close code 1013.

1. Optionally send `{"type":"start","sample_rate":16000}` (only 16 kHz is accepted).
2. Send binary frames of 16 kHz mono PCM16 little-endian audio.
3. Receive `{"type":"partial","text":"..."}` (the full hypothesis so far) whenever it changes.
4. Send `{"type":"flush"}` at the end of an utterance. You get
   `{"type":"final","text":"...","language":"en","language_source":"text"}` and the connection is
   ready for the next utterance.
5. Send `{"type":"close"}` or just disconnect.

`language` is the first of these that gives an answer, and `language_source` says which one did:

| `language_source` | Where the language came from |
|---|---|
| `stream_tag` | The model's own tag. In automatic mode it emits one (such as `<pt-BR>`) after each completed sentence; the last one of the utterance wins. It never punctuates an utterance's final sentence, though, so one-sentence turns rarely carry a tag. |
| `text` | The final transcript, classified by [lingua](https://github.com/pemistahl/lingua-py) restricted to `ASR_STREAM_LANGUAGES`, when the top language scores at least 0.7 (well under 5 ms per final). |
| `previous` | The previous final's language on the same connection, when the text is empty or too ambiguous (a lone name, "no"). |
| `null` | Nothing above gave an answer on the connection's first utterance; `language` is `null` too. |

**Metrics.** The ASR service serves Prometheus metrics on `/metrics`:
`voice_asr_stream_flush_seconds` (flush to final, the latency a caller feels),
`voice_asr_stream_feed_seconds` (compute per audio feed), `voice_asr_stream_connections_total{outcome}`
(one per connection: `accepted`, `busy`, `disabled`, `misconfigured`, `unavailable`),
`voice_asr_stream_refusals_total{code}` (an accepted connection closed for `unsupported_sample_rate`),
`voice_asr_stream_finals_total{language_source}`, `voice_asr_stream_errors_total`,
`voice_asr_stream_active` and `voice_asr_stream_engine_loaded`. `/health/detailed` reports
`stream.model_loaded` too.

### TTS Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/v1/audio/speech` | Generate speech (MP3, OPUS, AAC, FLAC, WAV, PCM) |
| `GET` | `/v1/audio/voices` | List available voices |
| `GET` | `/v1/models` | List available models |

### Health Endpoints (Both Services)

| Endpoint | Description |
|----------|-------------|
| `/health` | Simple liveness check |
| `/healthz`, `/healthcheck` | Kubernetes / Docker compatible probes |
| `/health/detailed` | Memory, swap, GPU, concurrency slots, model state |

---

## Voice Gateway (optional)

A third mode, `SERVICE_MODE=gateway`, that turns one utterance into a spoken reply:

```
audio in ─▶ ASR ─▶ agent (over NATS) ─▶ TTS ─▶ audio out
```

It **adds no model and no AI of its own.** It calls the ASR and TTS services over HTTP and asks an
existing agent on a [NATS](https://nats.io/) bus for the answer. That keeps it a small process that
starts in milliseconds, holds no GPU memory, and can be restarted without evicting a 1.8 GB model
from anyone's cache.

If you have no agent bus, you do not need this mode. The ASR and TTS services are independent of it.

### Run it

```bash
docker run -d --name voice-gateway -p 5003:5003 \
  -e SERVICE_MODE=gateway \
  -e GATEWAY_ASR_URL=http://voice-stack-asr:5001 \
  -e GATEWAY_TTS_URL=http://voice-stack-tts:5002 \
  -e GATEWAY_NATS_URL=nats://nats:4222 \
  -e GATEWAY_SELF_NAME=voice-gateway \
  -e GATEWAY_AGENT=my-agent \
  voice-stack:latest
```

With Compose it is behind a profile, because it needs a bus the compose file cannot provide:

```bash
docker compose --profile gateway up -d
```

### Use it

```bash
curl -X POST http://localhost:5003/v1/voice/exchange \
  -F 'file=@question.wav' -D headers.txt -o reply.opus
```

```bash
# Check the microphone path without spending an agent turn
curl -X POST http://localhost:5003/v1/voice/transcribe-only -F 'file=@question.wav'
```

### It always answers, and it says how it went

The caller is usually a person holding a microphone, and **an HTTP status code is not something they
can hear.** So a failed exchange still returns `200` with *speech* explaining the problem, and
reports what actually happened in headers:

| Header | Meaning |
|---|---|
| `X-Voice-Outcome` | `ok`, `no_speech`, `asr_failed`, `agent_timeout`, `agent_error`, `tts_failed` |
| `X-Voice-Degraded` | `false` only for `ok` |
| `X-Voice-Transcript` | what was heard, escaped |

| Situation | What the caller gets |
|---|---|
| agent does not reply in time | a spoken "that is taking too long" |
| the audio was noise, not speech | a spoken "say that again", and **the agent is never asked** |
| ASR fails | a spoken prompt to repeat |
| TTS fails | JSON containing the agent's answer as text, so the answer is not lost |
| everything fails at once | a handled result, never a stack trace |

The one case that returns JSON instead of audio is `tts_failed`, because there is no way to speak a
message when speech itself is what broke.

### Two things it deliberately will not do

**Audio never crosses the message bus.** Only the transcript and the reply text do. NATS has a ~1 MB
default payload and is a message bus rather than a media pipe, and raw household audio should not
exist as a routable message. This is structural, not a convention: the agent transport accepts and
returns `str`, with no parameter capable of carrying bytes.

**It defaults to a stock speaker.** If you clone a real person's voice, that clone is theirs. A good
one is mistakable for them by the people who know them, and a watermark is forensic rather than
audible — it can help establish misuse afterwards and prevents nothing at the moment it happens. Keep
cloned voices on networks you control, and set `GATEWAY_VOICE` deliberately rather than by accident.

### Configuration

| Variable | Default | Notes |
|---|---|---|
| `GATEWAY_PORT` | `5003` | |
| `GATEWAY_ASR_URL` | `http://localhost:5001` | |
| `GATEWAY_TTS_URL` | `http://localhost:5002` | |
| `GATEWAY_NATS_URL` | `nats://localhost:4222` | |
| `GATEWAY_SELF_NAME` | `voice-gateway` | Must match this service's identity on the bus **exactly** |
| `GATEWAY_AGENT` | `assistant` | The peer that answers |
| `GATEWAY_NATS_TOPIC` | `voice` | |
| `GATEWAY_NATS_INBOX_PREFIX` | empty | Reply inboxes go under `_INBOX.<user>`, the user from `GATEWAY_NATS_URL` (the agent's `AGENT_NATS_INBOX_PREFIX` works the same way). Set only to override; no user in the URL means the nats-py default |
| `GATEWAY_AGENT_TIMEOUT_S` | `60` | Bounds connect **and** request, so an exchange cannot hang |
| `GATEWAY_VOICE` | `default` | The engine's own default voice (a stock one, on purpose), so switching `TTS_ENGINE` needs no change here |
| `GATEWAY_AUDIO_FORMAT` | `opus` | |
| `GATEWAY_MIN_TRANSCRIPT_CHARS` | `2` | Below this, treated as noise and not sent to the agent |

The subject it publishes on is `agents.<GATEWAY_SELF_NAME>.dm.<GATEWAY_AGENT>.<GATEWAY_NATS_TOPIC>`,
which reads *from* `.dm.` *to*. If your bus restricts publishing to `agents.<self>.>`, getting
`GATEWAY_SELF_NAME` wrong is rejected **asynchronously**: the send still looks like it worked and the
message simply never arrives.

**How the answer comes back.** The message carries a reply inbox, a `msg_id` and an `ask_id`. A peer
may answer the inbox (NATS request/reply). With topic `ask` (the production compose) it may instead
publish a plaintext JSON message on `agents.<GATEWAY_AGENT>.dm.<GATEWAY_SELF_NAME>.reply` or
`....ask`, with `text` and either `in_reply_to` (our `msg_id`) or our `ask_id`; `status` of `working`
or `blocked` means "still going". The gateway needs subscribe permission on those two subjects as
well as on its inbox.

---

## Voice Agent: live calls (optional)

`SERVICE_MODE=agent` turns the stack into a live, interruptible voice call, in
the style of a phone assistant's voice mode. It runs a
[LiveKit Agents](https://docs.livekit.io/agents/) worker against a LiveKit
server you host: the caller's audio is transcribed by this project's ASR, the
reply is spoken by this project's TTS, and the caller can talk over it to
interrupt. Like the gateway, it holds no speech model of its own.

The **brain** is pluggable and only ever sees text:

| `AGENT_BRAIN` | What answers |
|---|---|
| `openai` (default) | Any OpenAI-compatible `/v1/chat/completions` endpoint (llama.cpp, vLLM, a hosted API): `AGENT_LLM_URL`, `AGENT_LLM_MODEL`, optional `AGENT_LLM_API_KEY` (bearer key), `AGENT_LLM_EXTRA_BODY` JSON, and `AGENT_LLM_SESSION_HEADER`: a header that carries `voice-<session id>` for servers that keep one conversation per session (e.g. `X-Hermes-Session-Id`). The session is the call, except for a [verified caller](#caller-sessions) |
| `nats` | An agent on a NATS bus, over request/reply (`AGENT_NATS_URL`, `AGENT_PEER`); each turn carries the call id and turn number so the peer can keep one conversation per call |

```bash
docker build --target agent -t voice-stack:agent .
docker run -d --network host -e SERVICE_MODE=agent \
  -e LIVEKIT_URL=ws://localhost:7880 -e LIVEKIT_API_KEY=... -e LIVEKIT_API_SECRET=... \
  -e AGENT_ASR_URL=http://localhost:5001 -e AGENT_TTS_URL=http://localhost:5002 \
  -e AGENT_LLM_URL=http://localhost:8080/v1 -e AGENT_LLM_MODEL=my-model \
  voice-stack:agent
```

Port `5004` serves a call page (`/`), short-lived room-scoped tokens
(`/token`), `/health` and Prometheus `/metrics`. Anyone who can load the page
can start a call, so put it behind whatever restricts access in your setup.
Browsers may refuse to let a page on a public site connect to a private
address, which is why the page is served by the agent itself.

### Caller sessions

With the `openai` brain and `AGENT_LLM_SESSION_HEADER` set, a **verified** caller keeps one brain session
across calls (`voice-caller-<hash>-<random>`); everyone else gets one per call.
Verified means someone other than the caller vouches for it:

- a client of `/token` that authenticated the caller itself (a telephony bridge)
  sends `X-Voice-Caller: <name>` with `Authorization: Bearer $AGENT_CALLER_TOKEN`.
  The name is signed into the call token and the holder cannot change it. A bad
  or unset token is `401`. Keep it on a trusted network or a TLS route.
- or a SIP trunk/number listed in `AGENT_AUDIO_MISSED_CALLERS`. **List only
  numbers the trunk itself authenticates** (extensions that register with your
  PBX). Never list caller ID arriving over a provider trunk: it can be spoofed,
  and whoever spoofs it continues that person's conversation.

Calls the agent places are never verified. The session is replaced after
`AGENT_SESSION_TTL_S` (12 h) without use, after `AGENT_SESSION_MAX_REQUESTS` (30)
turns that asked the brain, which the agent says aloud, or when the caller says "new session" or
"clear session" (`AGENT_SESSION_RESET_PHRASES`; the whole utterance, give or take
`AGENT_ASSISTANT_NAME`). Each is logged as `session_reset` and counted in
`voice_agent_session_resets_total{reason}`. `AGENT_SESSION_STATE_FILE` keeps
sessions across restarts; it holds hashes, not names or numbers.

Only the brain remembers: with `AGENT_BRAIN=audio` the talking model starts each
call blank and learns of earlier ones only by asking the brain. A verified caller
also gets answers that missed their last call.

### Outbound calls

An optional outbound-call API can ring one configured SIP destination. It is
disabled with `404` until both `AGENT_CALL_TOKEN` and `AGENT_CALL_TO` are set.
When enabled, send an authenticated `POST /v1/calls` with a spoken-friendly
`reason` and a lowercase `requested_by` identifier; the destination is always
server-side configuration, never request input. Poll `GET /v1/calls/{call_id}`
for the call status.

The policy checks, in order, for an active call, valid quiet-hours/timezone
configuration, quiet hours, the rolling 24-hour attempt cap, and the minimum
interval between attempts. Refused requests return `409`, `429`, or `503` as
appropriate. Call history is in memory, so a process restart also resets the
attempt history and daily cap. The outbound agent's first brain turn begins
with `[phone-system]`; brains should treat that as system context rather than
words spoken by the person on the phone.

`AGENT_CALL_TOKEN` must equal the token the caller holds. The deployment supplies it from
the operator's secret store; the caller keeps its own copy. Rotate one without the other and
`/v1/calls` answers `401 unauthorized` while every other route looks healthy — the symptom is
a caller that cannot dial, not a server that is down. Change both in the same window, redeploy
the agent, and confirm with `GET /v1/calls/probe-does-not-exist` using the caller's bearer:
`404 unknown_call` means the values match, `401` means they do not. `AGENT_CALLER_TOKEN` is a
different secret and is not the one compared here.

Relevant settings are `AGENT_CALL_TOKEN`, `AGENT_CALL_TRUNK_NAME`,
`AGENT_CALL_TO`, `AGENT_CALL_RING_TIMEOUT_S`, `AGENT_CALL_MAX_DURATION_S`,
`AGENT_CALL_QUIET_HOURS`, `AGENT_CALL_TIMEZONE`, `AGENT_CALL_MAX_PER_DAY`, and
`AGENT_CALL_MIN_INTERVAL_MIN`. Keep the bearer token on a TLS-protected route.

What it does on its own:

- **Language:** ASR detects the language (it is never told "English"), the
  reply voice switches per turn (`AGENT_VOICE_EN`, `AGENT_VOICE_PT`) and the
  default prompt answers in the caller's language.
- **Instant acknowledgement:** if the brain has said nothing
  `AGENT_ACK_AFTER_S` (0.4 s) after the caller stops, the agent says a short
  ack in the caller's language ("Okay.", "Certo."), rotating through
  `AGENT_ACKS_EN` / `AGENT_ACKS_PT` (`|`-separated). 0 turns it off.
- **Loading ticks:** after the ack, a soft "tuk ... tuk" plays on the
  background audio track until the brain's answer starts sounding (`AGENT_TICKS`,
  `AGENT_TICKS_DELAY_S`, `AGENT_TICKS_VOLUME`, `AGENT_TICKS_INTERVAL_S`;
  `AGENT_TICKS_MAX_TAIL_S` stops them if that audio never comes), so the wait
  never sounds like a dropped call. The sound is generated in code.
- **Long tool runs:** after the brain has spoken, a tool that keeps it quiet
  gets a progress line (`AGENT_PROGRESS_AFTER_S`), then the same ticks
  (`AGENT_TOOL_TICKS`, starting `AGENT_TOOL_TICKS_DELAY_S` after the line) until
  the brain's next words start sounding. This works independently of `AGENT_TICKS`.
- **Slow brain:** if it is still silent after `AGENT_FILLER_AFTER_S` (6 s),
  a thinking line follows (`AGENT_MSG_FILLER`, `AGENT_MSG_FILLER_PT`). A fast
  answer gets none of these, and no filler is sent back to the brain as history.
- **Dead brain:** a timeout or error before the first words becomes a spoken
  apology in the turn's language (`AGENT_MSG_APOLOGY`, `AGENT_MSG_APOLOGY_PT`),
  never silence. The deploy allows 45 s (`AGENT_BRAIN_TIMEOUT_S`), since a
  tool-using brain can take 20 s before it says anything.
- **Tool-using brains:** an agent server that reports tool activity as named
  SSE events on the same chat-completions stream (Hermes sends
  `event: hermes.tool.progress` with `status: running|completed`; any
  `*.tool.progress` event is read) lets the agent speak what the brain said
  *before* a tool the moment the tool starts, instead of after it (LiveKit
  would otherwise hold that sentence until more text arrives). If a tool then
  runs `AGENT_PROGRESS_AFTER_S` (4 s) with nothing said, one short line follows
  (`AGENT_MSG_PROGRESS`, `AGENT_MSG_PROGRESS_PT`), once per quiet stretch.
  `voice_agent_tool_turns_total{preamble="yes|no"}` counts tool turns by
  whether the brain spoke before its first tool. Thinking and progress lines
  accept several `|`-separated phrases, which take turns.
- **Noisy rooms:** background speech never goes quiet, so a turn also ends
  after `AGENT_MAX_USER_TURN_S`.
- **Streaming ASR (opt-in):** `AGENT_STT_MODE=stream` sends the caller's audio
  to the ASR [`/v1/stream`](#streaming-asr-optional-experimental) WebSocket as
  they speak, instead of one request per pause. The turn still ends on VAD
  silence, which sends the `flush`; the final transcript and its language come
  back from the stream. If the stream refuses (`busy`, `disabled`), cannot be
  reached, stalls (no final within `AGENT_ASR_STREAM_FINAL_TIMEOUT_S` of a
  flush, a send blocked that long, or unanswered pings) or fails mid-call,
  that call carries on in batch mode, with the
  utterance in progress replayed so nothing is lost, and
  `voice_agent_stt_stream_fallbacks_total{reason}` counts it.
- **Metrics** say where a slow turn spent its time:
  `voice_agent_stage_seconds{stage="eou|stt|brain_first_text|tts_first_audio"}`,
  plus turns by outcome, brain failures by kind, barge-ins and calls. In
  stream mode `stt` is the time from the flush to the final transcript.

| Variable | Default | Description |
|----------|---------|-------------|
| `AGENT_STT_MODE` | `batch` | `batch` (one ASR request per VAD segment) or `stream` (the `/v1/stream` WebSocket, batch as fallback) |
| `AGENT_ASR_STREAM_URL` | empty | Streaming WebSocket URL; empty derives it from `AGENT_ASR_URL` (`http` becomes `ws`, `https` becomes `wss`, plus `/v1/stream`) |
| `AGENT_ASR_STREAM_FINAL_TIMEOUT_S` | `2.0` | Seconds a flush may go without a final (or a send may block) before the call falls back to batch |
| `AGENT_ASR_PRIMARY_URL` | empty | A batch ASR tried first for every utterance (typically a GPU service with a bigger model); `AGENT_ASR_URL` becomes its fallback for the same audio. Empty = `AGENT_ASR_URL` alone |
| `AGENT_ASR_PRIMARY_TIMEOUT_S` | `3.0` | Seconds to wait for the primary before the fallback transcribes the same audio |
| `AGENT_ASR_PRIMARY_COOLDOWN_S` | `30.0` | After a primary failure, skip it for this long, so a dead host costs one timeout rather than one per turn. Counted in `voice_agent_stt_primary_fallbacks_total{reason}`; `voice_agent_stt_requests_total{service}` shows which ASR answered |
| `AGENT_PREEMPTIVE_GENERATION` | `false` | Start the reply before the turn is final. Applies to the `openai` brain only: a `nats` peer would receive every discarded speculative turn, so it never gets it |

## TTS Engines

The engine is chosen once, at boot, with `TTS_ENGINE`. The API (`/v1/audio/speech`,
`/v1/audio/voices`) is the same for both.

| | Kokoro (`kokoro`, default) | Coqui XTTS-v2 (`coqui`) |
|---|---|---|
| Speed on CPU | faster than real time | seconds per sentence |
| Voice cloning | no | yes, from `.wav` samples |
| Languages | en-US, en-GB, pt-BR, es, fr, it, hi | 16 incl. pt, ja, zh |
| Image | `:kokoro` (slim), `:xtts` / `:latest`, `:cuda`, `:rocm` | `:xtts` / `:latest`, `:cuda`, `:rocm` |
| GPU | `:cuda` (`TTS_KOKORO_DEVICE=cuda`); CPU in `:rocm` | `:cuda` and `:rocm` (`TTS_DEVICE=cuda`) |
| `default` voice | `TTS_KOKORO_DEFAULT_VOICE` (`af_heart`) | `TTS_XTTS_DEFAULT_VOICE` (`Claribel Dervla`) |

Kokoro voices are bound to a language (`pf_dora`, `pm_alex` and `pm_santa` are Brazilian
Portuguese; `GET /v1/audio/voices` lists them all), so the language comes from
`TTS_FORCE_LANG`, then the request, then the voice itself. The model files are baked into
both images; set `TTS_KOKORO_MODEL_PATH=/app/models/kokoro/kokoro-v1.0.int8.onnx` for the
int8 model, about twice as fast with some quality cost.

An unknown `TTS_ENGINE`, or an engine the image does not ship, fails the start with the
image to use instead. Nothing silently falls back to another engine.

Kokoro phonemizes with espeak-ng, which copies its shared library into a temporary
directory and loads it from there, so `/tmp` must be writable **and allow exec**. A
read-only root filesystem or a `noexec` tmpfs on `/tmp` makes every synthesis fail with
`failed to map segment from shared object`; mount `--tmpfs /tmp:exec` if you lock the
container down.

---

## Voice Cloning (TTS)

Requires `TTS_ENGINE=coqui` and the full image.


Add `.wav` files to the voices directory and they become available as voice options:

```bash
# Add a voice sample (6-12 seconds, clear audio, single speaker)
cp my-voice.wav voices/

# Use it
curl -X POST http://localhost:5002/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input": "Hello in my voice", "voice": "my-voice"}'
```

Mount the voices directory in Docker: `-v ./voices:/app/voices:ro`

---

## Resource Requirements

| Setup | CPU | RAM | Disk | Notes |
|-------|-----|-----|------|-------|
| ASR (CPU, base model) | 4+ cores | 4 GB | 2 GB | Good for short clips |
| ASR (GPU, large-v3) | 2+ cores | 4 GB + 4 GB VRAM | 6 GB | Best accuracy |
| TTS Kokoro (CPU) | 2+ cores | 1 GB | 1 GB | Faster than real time |
| TTS XTTS (CPU) | 4+ cores | 8 GB | 4 GB | Slow but works |
| TTS (GPU) | 2+ cores | 4 GB + 4 GB VRAM | 4 GB | Recommended for real-time |
| Both (GPU) | 4+ cores | 8 GB + 8 GB VRAM | 10 GB | Full stack on one machine |

Models are downloaded on first request and cached in Docker volumes.

---

## Development

```bash
git clone https://github.com/vyscava/voice-stack.git
cd voice-stack
pip install hatch nox pre-commit
hatch env create
pre-commit install

# Run with hot reload
hatch run run_asr    # ASR on :5001
hatch run run_tts    # TTS on :5002

# Quality checks
hatch run fmt        # Format (Black + Ruff)
hatch run lint       # Lint
hatch run test       # All tests
hatch run cov        # Coverage report
```

Swagger UI available at `/docs` on each running service.

---

## Repository Structure

```
voice-stack/
├── src/
│   ├── asr/               # ASR microservice (Faster-Whisper, OpenAI Whisper)
│   ├── tts/               # TTS microservice (Kokoro, Coqui XTTS-v2)
│   ├── core/              # Shared settings, logging, middleware
│   └── utils/             # Audio processing, language detection, text helpers
├── compose/deploy/        # Production stacks deployed by CI (asr.yml, tts.yml, gateway.yml)
├── scripts/               # Installers, systemd helpers, build automation
├── docs/                  # Architecture, concurrency, load testing, cheat sheets
├── voices/                # Voice samples for TTS cloning
├── tests/                 # Unit + integration test suites
├── Dockerfile             # CPU images: full (default target) and slim (--target kokoro)
├── docker/                # GPU images: Dockerfile.cuda (NVIDIA), Dockerfile.rocm (AMD)
├── Dockerfile.ci          # CI image with dev dependencies
├── docker-compose.yml     # Local compose (CPU)
├── docker-compose.{cuda,rocm}.yml  # GPU overrides for docker-compose.yml
├── pyproject.toml         # Hatch project configuration
└── .gitlab-ci.yml         # CI/CD pipeline
```

---

## Further Reading

- [`DOCKER_DEPLOYMENT.md`](DOCKER_DEPLOYMENT.md) — Docker builds, CI pipeline, release process, GPU setup
- [`scripts/SERVICE_INSTALLATION.md`](scripts/SERVICE_INSTALLATION.md) — Systemd installation, updates, troubleshooting
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Component design and request flows
- [`docs/CONCURRENCY_FEATURES.md`](docs/CONCURRENCY_FEATURES.md) — Resource guards, semaphores, idle unloading
- [`docs/LOAD_TESTING.md`](docs/LOAD_TESTING.md) — Performance benchmarks
- [`docs/WHISPER_CHEAT_SHEET.md`](docs/WHISPER_CHEAT_SHEET.md) — Model size vs accuracy tradeoffs

---

## Acknowledgements

- [SubGen](https://github.com/McCloudS/subgen) — Bazarr FastAPI project whose subtitle routing design influenced the Bazarr endpoints here
- [whisper-asr-webservice](https://github.com/ahmetoner/whisper-asr-webservice) — Inspiration for OpenAI-compatible ASR workflows
- [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (Apache 2.0) and [kokoro-onnx](https://github.com/thewh1teagle/kokoro-onnx) (MIT) — the default TTS engine

---

## License

MIT License &copy; 2025 Vitor Bordini Garbim. TTS components also require acceptance of the [Coqui Public Model License](https://coqui.ai/cpml); see `scripts/accept_coqui_license.sh` for the automated acceptance flow.
