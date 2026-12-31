# satyrn-agent: what actually breaks here

Each line comes from a fix commit in this repository or a rule written after a review
found the problem. Read this when you touch patches, decode paths, model identity or
platform builds.

## Patch series

- **Keep patch numbers unpadded.** `03` is not `3`. Padding breaks the comparison
  against pinned upstream, and a fix commit exists for it.
- **Stabilize exported patch headers.** Export must produce byte-stable headers. A fix
  commit exists for headers that drifted between runs. Normalize common, qwen35 and
  qwen4 headers the same way.
- **Consume normalized subject headers.** Patch subjects are normalized on export and
  must be consumed in that form; a mismatch reads as a different patch.
- **Pin the exported subject prefix.** The prefix is part of what the comparison checks.
- **Check for retirement before re-adding a patch.** Several Qwen4 patches were retired
  because upstream now covers them. Read
  `docs/reports/2026-12-18-qwen4-upstream-patch-retirement.md` first, and record the
  evidence rather than assuming a patch is needed.

## Decode and speculation

- **Presence penalty and host speculation do not mix.** Presence-penalized host
  speculation needs plain decode; a fix commit exists for the combination producing
  wrong output. If you change either path, run the other one.
- **Preserve common-only model identity.** Qwen4 identity came out of `patches/common/`
  in a way that a model-specific change could overwrite. A fix commit (#93) exists. When
  you move work between `common/` and a model directory, check what carries identity.
- **Flatten the Qwen4 mid path deliberately.** Mid handling was flattened with review
  evidence recorded; do not reintroduce nesting without the same evidence.

## Platform builds

- **Metal 4 needs the macOS 26+ SDK.** A fix commit exists for compiling that path with
  an older SDK. State the SDK when you report a Metal result.
- **CUDA stability is per architecture.** Bonsai CUDA was stabilized on Ada with 4090
  evidence recorded (#91). A CUDA claim names its card and its profile; a default-context
  gate at `ctx=100000` needs roughly 8.4 GiB free on the device.

## Tooling traps

- **Bare `pytest` or `ruff check .` is wrong here.** Both follow `.cache/ds4/` worktrees
  and `.devenv/`. Run prek over the full tree instead.
- **Suppression needs a reason.** No blanket ignores, no broad per-file ignores to make a
  check pass. Every suppression is narrow, specific and justified by a real checker
  limitation or project contract — and never changes public behaviour to satisfy a linter.
- **ShellCheck directives have a shape.** A dynamic `source` needs a repository-relative
  `shellcheck source=...`. A sourced Bash library without a shebang needs an explicit
  `shellcheck shell=bash`. Do not disable source following or warning categories globally.
- **Static analysis is not a behaviour test.** After ShellCheck-driven edits, run the
  shell suite.
- **Do not commit generated state.** No build output, native libraries, traces, virtual
  environments or local `.devenv` state.

## Review and models

- Author-side correctness review happens before a person reviews the pull request, using
  the upstream `pr-review-loop` skill installed at user level, never into this repository.
- **Open-weight models only** for development, runtime and review: ADR 0002 supersedes
  ADR 0001. See [review.md](review.md).
