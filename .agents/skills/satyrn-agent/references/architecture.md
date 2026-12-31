# satyrn-agent: how this repository is built

Read this before you change anything, so the change lands in the right layer.

## What the repository actually is

A customisation of ds4-py that runs against a **patched** ds4 engine
([dwarfstar.sh](https://dwarfstar.sh/)). Two layers, and they are not the same kind
of code:

- `src/satyrn_agent/` — the typed Python package: DFlash bindings, session policy,
  native sampling defaults, think-budget closing, host-driven speculative decode.
- `patches/` + `tools/` — a Bash patch series applied to pinned upstream ds4 C source.

The `satyrn-agent` command reuses ds4-py's agent CLI, runtime, tools, persistence and
TUI, and adds Satyrn's DFlash and think-budget controls. Upstream code stays upstream:
the rule is to use upstream-tested behaviour rather than duplicate a patch.

## The Python package and what each part owns

| Path | What it owns |
|---|---|
| `cli.py` | Entry point; wraps the ds4-py agent CLI |
| `settings.py` | Resolves project and downstream CLI settings **before** native open |
| `config.py`, `config_io.py` | Validation: integer bounds, MTP minimums, think-bias, document shape |
| `_generated/config.py` | TypedDict documents generated from the schema. **Never hand-edit.** |
| `schemas/satyrn-config.schema.json` | The versioned config contract |
| `bindings.py`, `engine.py`, `controller.py` | Native library binding, engine open, run control |
| `capabilities/sampling.py`, `capabilities/think_budget.py` | Sampling defaults and think-budget behaviour |
| `dflash.py`, `mtp.py` | Drafter speculation and multi-token prediction |
| `pax.py`, `pax_entrypoint.py`, `pax_launcher.py` | Container entry and launch |
| `errors.py` | `ConfigurationError`, `MissingDrafterPath` and friends |
| `banner.py`, `banner_art.py`, `eval_events.py` | Presentation and event recording |

Settings resolve before the native library opens, so a bad value fails as a
`ConfigurationError` with its source file named, not as a native failure. Keep that
order: validation in `config.py`, resolution in `settings.py`, nothing validated late.

## The config contract has one source of truth

`schemas/satyrn-config.schema.json` is the versioned contract. `datamodel-code-generator`
writes `src/satyrn_agent/_generated/config.py` from it, and scenario configs reference
the same production schema. To change a config key: edit the schema, regenerate, then
change validation and callers. Editing `_generated/` by hand is not a fix; it is undone
by the next generation.

## The patch pipeline

```
patches/common/     model-independent work plus the ten-patch bootstrap series
patches/qwen4/      Qwen4 policy and implementation
patches/qwen35/     dense qwen35 policy and implementation
tools/ds4-sync      materialize the patched source under .ds4/tree
tools/ds4-export    regenerate the owned patch directory from the selected target
tools/ds4-check     verify patches against pinned upstream; --build reconstructs it
```

The patch series is per-model. `patches/common/` carries model-independent work; a
model directory carries that model's policy. A retired patch stays retired with its
evidence in `docs/reports/2026-12-18-qwen4-upstream-patch-retirement.md` — check
there before you re-add something upstream now handles.

Patch numbers are unpadded, and exported patch headers are normalized. Both are the
subject of fix commits: a padded number or an unstable header breaks the comparison
against pinned upstream. Run `ds4-check` before committing patch changes.

## Two gates, and only one runs by default

| Gate | What it needs | What it proves |
|---|---|---|
| prek full tree + portable shell suite + CPU builds | nothing but devenv | the code is sound and portable |
| `tests/ds4_e2e_test.sh`, local-only | a real patched engine, pinned models | Metal/GGUF acceptance |

Portable tests do **not** establish live parity. A green default run never proves a
model-backed claim; say which gate produced a number. `tests/ds4_e2e_test.sh` is
read-only with respect to the tracked patches.

## Models are pinned by revision and hash

Target and drafter models download at a pinned repository revision and must pass their
recorded `sha256sum -c`. Do not download a drafter from a current `main` revision: the
pinned revision contains the artifact that passes the acceptance gate. The drafter path
is required only for Metal DFlash; CUDA uses serial decoding and needs no drafter.

## Environment facts worth knowing before you start

- devenv + uv is canonical on macOS and Linux. Enter `devenv shell` before any project
  command, then `uv sync --frozen`.
- `devenv.yaml` permits unfree CUDA packages (`cuda_nvcc`, `cuda_cudart`, `cuda_cccl`,
  `cuda_compat`, `cuda_nvrtc`, `libcublas`, `cuda_sanitizer_api`). That list is the
  CUDA story, and it is deliberate.
- Never run bare `pytest` or `ruff check .`: both follow `.cache/ds4/` worktrees and
  `.devenv/`. Use prek.
