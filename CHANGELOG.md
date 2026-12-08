# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

- TTS: `docker/Dockerfile.kokoro-cuda` and `compose/deploy/tts-owui-gpu.yml` run read-aloud Kokoro on an NVIDIA GPU, with the CPU service kept as fallback. One sentence: about 0.34 s on an RTX 3060, 2.5 s on that host's CPU.
- TTS: busy synthesis slots can queue requests, first come first served (`TTS_QUEUE_MAX`, `TTS_QUEUE_TIMEOUT_S`). Off by default (429 at once, as before). On for the read-aloud deployment (`compose/deploy/tts-owui.yml`), where a client asks for every sentence of a reply at once and sentences past the second were lost. The slot count stays 2, which bounds memory and CPU.
- The gateway also accepts an agent's answer published back as a message on `agents.<agent>.dm.<self>.reply` or `.ask` that cites the question's `msg_id` or `ask_id`, and no longer takes a stream's acknowledgement for the answer. The deploy compose publishes on topic `ask`.
- The gateway no longer logs any part of a transcript: the exchange line carries its length and a request id, which the agent also receives.
- Every deploy compose sets `ORT_DISABLE_TELEMETRY=1`: onnxruntime's vendor telemetry is on by default.
- 2026-12-07: the CPU batch ASR keeps no audio or transcript at rest, as the GPU one already did: `/tmp` in memory (2 GiB, enough for two 500 MB uploads), no swap, no core dumps, transcript cache off; memory limit 4 GiB. The subtitle endpoint (`/asr`) no longer writes each transcript to `/tmp` (its `X-Temp-Path` header is gone), and both health probes write a byte, since an empty file succeeds on a full tmpfs.
- 2026-11-29: adopted the repo-standards baseline (CHANGELOG, decision records, MR template) per `gitops/gitlab#28` (Vitor, 2026-11-28). Later changes are recorded here.
