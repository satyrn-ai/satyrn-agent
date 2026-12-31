# Instructions for coding agents

Run commands from the repository root. Keep the devenv + uv workflow canonical on
macOS and Linux. Do not install a second Python environment or a second hook
runner.

## Skills

Load [Satyrn Pi Agent](.agents/skills/satyrn-agent/SKILL.md) before you change anything in
this repository, including a one-line fix. It carries the devenv and uv workflow, the prek
gate, the model-free suites and their coverage gate, the typing and shell policy, the frontier-model rules from ADR 0002, and the author-side review loop.

- [Model policy](.agents/skills/satyrn-agent/references/model-policy.md) — which model may
  write here, how to name the weights you ran, and what never goes into a record.
- [Architecture](.agents/skills/satyrn-agent/references/architecture.md),
  [typing](.agents/skills/satyrn-agent/references/typing.md),
  [shell](.agents/skills/satyrn-agent/references/shell.md),
  [CUDA](.agents/skills/satyrn-agent/references/cuda.md),
  [review loop](.agents/skills/satyrn-agent/references/review.md),
  [gotchas](.agents/skills/satyrn-agent/references/gotchas.md) — load the one your change
  touches.

The 🪐 marker in your harness means the project skill loaded and your agent is working with
this repository as intended. No marker means it did not load: check before you trust the work.
Do not add other skills to this repository. Contributor skills install into your own skill
directory.

## Repository

This is the satyrn-agent repository. See `README.md` for the project overview,
current status, patch-tooling workflow, and repository layout.

## Set up the environment

Enter devenv before project commands, then synchronize the locked dependencies and install
the Git hooks once:

```bash
devenv shell
uv sync --frozen
uv run --frozen prek install
```

`devenv.lock` pins the Nix inputs and the Python 3.14 interpreter; `uv.lock` pins Python
tools and packages, and `UV_PYTHON_DOWNLOADS=never` stops uv downloading another
interpreter. The shell is CUDA-free by default: [CUDA](.agents/skills/satyrn-agent/references/cuda.md)
states the `DS4_CUDA=1` gate and the wrapper that sets it.

## Run checks

Run the complete static gate after relevant changes:

```bash
uv run --frozen prek run --all-files --show-diff-on-failure
```

This includes Ruff lint and format, ty, ShellCheck, TOML, YAML, JSON, GitHub
workflow schema checks, actionlint, and the Python-only `TypeGuard` ban. Do not
run only changed files when a change can affect types, formatting, or sourced
shell code elsewhere.

Run the portable shell regression suite:

```bash
bash tests/ds4_tools_test.sh
```

Run the portable Python suite and its coverage gate:

```bash
uv run --frozen pytest tests/e2e/model_free \
  --cov=satyrn_agent --cov-branch --cov-report=term-missing \
  --cov-fail-under=100
```

Unit tests are auxiliary only: parameterized value validation, and complex doubles required
by exceptions or external services. Production external config uses
`schemas/satyrn-config.schema.json`, generated TypedDicts and `config_from_dict`;
regenerate both named jobs after a schema edit. Do not use Pydantic BaseModel or TypeAdapter.
For workflow changes, also run `actionlint .github/workflows/ci.yml
.github/workflows/ds4-tools.yml`.

Portable tests do not prove native inference or live model parity: [CUDA](.agents/skills/satyrn-agent/references/cuda.md)
names the real patched-engine suite, and [docs/development.md](docs/development.md) covers native
builds and backend selection.

## Typing and lint policy

- Use `TypeIs`, never `TypeGuard`, for custom type-narrowing validators. prek rejects the
  other name in Python files.
- Prefer precise domain types, `TypedDict`, `Protocol` and generics; validate dynamic values at
  their boundary rather than casting them through ordinary modules.
- Use safe fixes only. Never use `--unsafe-fixes`, blanket suppression comments or broad
  per-file ignores to make a check pass; keep every suppression narrow and justified.

[Typing](.agents/skills/satyrn-agent/references/typing.md) states the typing_extensions split, the
sentinel form, PEP 695 aliases and how to justify a suppression.

## Shell policy

ShellCheck covers tools and shell tests through prek. Do not disable source following or
warning categories globally; add a narrowly scoped directive with a reason.
[Shell](.agents/skills/satyrn-agent/references/shell.md) gives the `shellcheck source=...` and
`shellcheck shell=bash` forms, and the suite to run after a ShellCheck-driven edit.

## Tests

Write a focused failing test before you change runtime behaviour, watch it fail, then make the
smallest change that passes it. Run the focused test for what you changed, then the complete
static gate and the portable shell suite. Existing tests must not be weakened to make a refactor
pass. Do not commit generated build output, native libraries, traces, virtual environments or
local `.devenv` state.

[Architecture](.agents/skills/satyrn-agent/references/architecture.md) and `tests/e2e/README.md`
cover model-free scenarios, live corpus cases and inline snapshots.

## Pull request review

Agent correctness review happens on the author's side, before a person reviews the pull
request. Run the [pr-review-loop](https://github.com/rochecompaan/patchmill/tree/main/skills/pr-review-loop)
skill from your own skill directory — never this repository — before you request human review
and again after any push, including a push that answers a reviewer.

[Review loop](.agents/skills/satyrn-agent/references/review.md) states the reviewer-model rules,
what the "Review evidence" section must carry, what human reviewers read, and the commit style.
