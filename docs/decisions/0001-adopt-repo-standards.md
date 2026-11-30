# 0001 — Adopt the repo-standards baseline

**Date:** 2026-11-29 · **Status:** adopted · **Deciders:** Vitor (2026-11-28, `gitops/gitlab#28`), executed by hercules

## Context
Vitor wants every repo to carry a README, a CHANGELOG, a `docs/` directory and decision records, with MRs stating Why / Expected result / Final outcome. The 2026-11-28 audit in `gitops/gitlab#28` found this repo missing its decision-record directory (coverage per the #28 table; re-checked live before this MR was opened).

## Options tried
- (a) leave the standards to convention — rejected: the audit found 0 fully compliant repos of 130.
- (b) enforce everything instance-wide — Premium/Ultimate-only per the #28 matrix; not available now.
- (c) files-first adoption per repo (this MR); the CI baseline and settings reconciliation follow in `gitops/ci-templates` S1 and the S4 lane.

## What worked
Files-only adoption: the repository gains the missing standard files without touching CI or settings, so nothing that runs changes behavior.

## What failed and why
nothing yet; this is this repo's first decision record of the file-first pass.

## Decision
Adopt the baseline: keep this CHANGELOG, record future decisions under `docs/decisions/NNNN-*.md`, and use `.gitlab/merge_request_templates/Default.md` for MR structure.

## Consequences
Every MR should use the Default template. The merge checks ("pipelines must succeed", "all threads resolved") are turned on repo-wide by the S4 reconciler later, after this repo has its CI path (S1 lane; nothing is forced in this MR).
