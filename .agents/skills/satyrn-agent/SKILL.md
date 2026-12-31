---
name: satyrn-agent
description: "Required for any work in the satyrn-agent repository. Covers the devenv plus uv workflow, the complete prek static gate, the model-free test suites and their 100 percent coverage gate, the typing and shell policy, the frontier-model rules from ADR 0002, and the author-side PR review loop. Use whenever the task changes code, tests, patches, schemas or configuration here."
---

# 🪐 satyrn-agent: how work happens here

Load this skill before you change anything in the repository. `AGENTS.md` is the
index and it wins when this skill and it differ. Run every command from the
repository root.

Keep the devenv plus uv workflow canonical on macOS and Linux. Do not install a
second Python environment or a second hook runner.

## Model policy, from ADR 0002

Read `docs/adr/0002-frontier-model-consultation.md` at the repository root before
you choose a model. It supersedes ADR 0001. The rules that bind an agent:

- Production inference and model-assisted development and review use open-weight
  models. Production configuration must not depend on OpenAI, Anthropic or Google
  Gemini models.
- A coding agent session that works directly with this repository must not consult
  a frontier-lab model, directly or through subagents.
- No frontier text, code, patches, tests, review findings or wording enters the
  repository or the review record. The one exception is a disclosed Markdown file
  in the pull request review evidence, written for a human consultation that
  already had an open-weight review first.
- Open weights alone do not prove a use is permitted. The current license and
  service terms must permit harness development and fine-tuning, and that review
  is recorded with the model choice.
- The current review providers are DeepSeek and Kimi. A provider change needs the
  same license and terms review.

If you cannot meet these rules for a task, say so before you start.

## Set up the environment

```bash
devenv shell
uv sync --frozen
uv run --frozen prek install
```

`devenv.lock` pins the Nix inputs and the Python 3.14 interpreter. `uv.lock` pins
Python tools and packages, and `UV_PYTHON_DOWNLOADS=never` stops uv downloading
another interpreter. The shell is CUDA-free by default; `DS4_CUDA=1` adds the
pinned CUDA 12.9 toolchain, and CUDA builds run through `tools/ds4-cuda.sh`.

## Run the gate after relevant changes

```bash
uv run --frozen prek run --all-files --show-diff-on-failure
bash tests/ds4_tools_test.sh
uv run --frozen pytest tests/e2e/model_free \
  --cov=satyrn_agent --cov-branch --cov-report=term-missing \
  --cov-fail-under=100
```

Run the whole static gate, not only changed files, when a change can affect
types, formatting or sourced shell code elsewhere. The gate covers Ruff lint and
format, ty, ShellCheck, TOML, YAML, JSON, GitHub workflow schemas, actionlint,
generated scenario types, pyproject-fmt and the `TypeGuard` ban.

Portable tests do not prove native inference or live model parity. See
`docs/development.md` for native builds, backend selection and live checks. Model-
free coverage does not prove live DFlash parity.

## Write a test

Write a focused failing test before you change runtime behaviour. Run it, watch
it fail, implement the smallest change, run it again. Keep mechanical formatting
and behavioural changes in separate commits. Do not weaken an existing test to
make a refactor pass.

Unit tests are auxiliary only: parameterized value validation, and complex doubles
required by exceptions or external services. Production external configuration
uses `schemas/satyrn-config.schema.json`, generated TypedDicts and
`config_from_dict`; regenerate both named jobs after a schema edit. Do not use
Pydantic BaseModel or TypeAdapter.

Do not commit generated build output, native libraries, traces, virtual
environments or local `.devenv` state.

## Never publish private data

Do not put personal information, network detail or credential material in a repository,
a pull request, an issue, a commit message or a comment. That covers account names and home
paths, hostnames, private addresses, ports, keys and tokens. Report a finding by its effect,
not by the value that exposes it: say "the endpoint answered on a private port", not the
address. Redact before you commit, not after a reviewer asks.

Your agent may print your home path, hostname, model route or a key while answering an unrelated question. Read every output before you paste or commit it.
## Read next

| Task | File |
|---|---|
| Where a change goes, the patch pipeline, the config contract, the two gates | [references/architecture.md](references/architecture.md) |
| Before touching patches, decode paths, model identity or platform builds | [references/gotchas.md](references/gotchas.md) |
| Typing, lint and suppression policy | [references/typing.md](references/typing.md) |
| Shell scripts and ShellCheck directives | [references/shell.md](references/shell.md) |
| CUDA work and native builds | [references/cuda.md](references/cuda.md) |
| Before you open a pull request, and the review loop | [references/review.md](references/review.md) |
| Choosing a model or agent, adding a commit trailer | [references/model-policy.md](references/model-policy.md) |
