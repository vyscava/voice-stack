# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

- Every deploy compose sets `ORT_DISABLE_TELEMETRY=1`: onnxruntime's vendor telemetry is on by default.
- 2026-12-07: the CPU batch ASR keeps no audio or transcript at rest, as the GPU one already did: `/tmp` in memory (2 GiB, enough for two 500 MB uploads), no swap, no core dumps, transcript cache off; memory limit 4 GiB. The subtitle endpoint (`/asr`) no longer writes each transcript to `/tmp` (its `X-Temp-Path` header is gone), and both health probes write a byte, since an empty file succeeds on a full tmpfs.
- 2026-11-29: adopted the repo-standards baseline (CHANGELOG, decision records, MR template) per `gitops/gitlab#28` (Vitor, 2026-11-28). Later changes are recorded here.
