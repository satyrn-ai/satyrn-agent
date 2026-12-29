# satyrn-agent

🚧 *This repo is under active development.*

The downstream agent from the ds4-py design: a customisation of ds4-py that
runs against a patched [ds4](https://dwarfstar.sh/) engine (dense qwen35 on Metal, DFlash speculative
decode).

## Development status

Current status: patch-series tooling and the initial typed `satyrn_agent`
package. The package implements optional DFlash bindings, session policy,
native sampling defaults, optional soft or forced think-budget closing, and host-driven speculative
decode. Real Metal/GGUF acceptance is a separate explicit gate; portable tests
do not establish live parity. The `satyrn-agent` command reuses ds4-py's agent
CLI, runtime, tools, persistence, and TUI with Satyrn's DFlash and
think-budget controls.

`ds4-sync`, `ds4-export`, and
`ds4-check` are registered as devenv commands and also run standalone from
`tools/`. The patch series is now the per-model layout: `patches/common/`
(model-independent host extensions and Metal language-version pins) plus
`patches/qwen35/` (the dense qwen35 policy and implementation). The migrated
series reconstructs the same Git tree and filesystem bytes as the former flat
ten-patch bootstrap series, and the tools are exercised against the repo's own
series in addition to the test suite.

## Run Satyrn Agent

This quickstart uses the Qwen3.8 target model on Metal and CUDA. The Metal
command also enables DFlash, in which a drafter proposes tokens and the target
model verifies them. Qwen DFlash currently requires Metal. The CUDA command
uses serial decoding and does not need a drafter. The recorded Qwen DFlash
acceptance results use Metal, and the recorded CUDA coverage includes Qwen
serial decoding.

### 1. Set up the repository

Install devenv before you start. Enter the repository shell and synchronize the
locked Python dependencies:

```bash
devenv shell
uv sync --frozen
```

The devenv shell provides uv and the native build tools. Run the remaining
commands from the repository root in this shell.

### 2. Download and check the models

Both backends need the target model. Set its path and download it at the pinned
repository revision. The `uvx` command runs the Hugging Face CLI without
installing another Python environment:

```bash
export MODEL_DIR="$HOME/models"
export TARGET_MODEL="$MODEL_DIR/Qwen3.8-27B-Q4_K_M.gguf"
mkdir -p "$MODEL_DIR"
uvx --from huggingface-hub hf download \
  lmstudio-community/Qwen3.8-27B-GGUF Qwen3.8-27B-Q4_K_M.gguf \
  --revision 5a7da681f60570ab5b439a587e912d2e5eddb582 \
  --local-dir "$MODEL_DIR"
```

Check the target model against its pinned SHA-256 hash:

```bash
printf '%s  %s\n' \
  'e00082f779fa385cee8c68a3ec8833a75778cc87272240b942f74e0b8243e520' "$TARGET_MODEL" \
  | sha256sum -c -
```

If you will use Metal with DFlash, set the drafter path and download its pinned
artifact:

```bash
export DRAFTER_MODEL="$MODEL_DIR/dflash-Qwen3.8-27B-Q4_0.gguf"
uvx --from huggingface-hub hf download \
  ggml-org/Qwen3.8-27B-GGUF dflash-Qwen3.8-27B-Q4_0.gguf \
  --revision a316ea527fde32c12487be7574e2db5ac2ad2a7e \
  --local-dir "$MODEL_DIR"
printf '%s  %s\n' \
  '0a994382adf17c720c9e5d4292f57344f3b445f058d3e9d5b0f601ae7d6ca3c4' "$DRAFTER_MODEL" \
  | sha256sum -c -
```

Each `sha256sum` command must report `OK`. Do not download the drafter from the
current `main` revision. The pinned revision contains the artifact that passes
the corpus identity check.

### 3. Build and check the native library

Satyrn Agent loads a patched ds4 native library. Set a shell variable that
keeps the library and its native interface manifest under the ignored `.ds4`
directory:

```bash
DS4PY_HOME="$PWD/.ds4/ds4py"
ds4-sync --model qwen35
```

The `ds4-sync` command materializes the patched source under `.ds4/tree`. Build
only that tree with the ds4-py package pinned in `pyproject.toml`. The command
prefixes below pass `DS4PY_HOME` only to the build and check commands. This
keeps stock-interface session storage in its normal user directory.

On macOS with Metal, run:

```bash
DS4PY_HOME="$DS4PY_HOME" uv run --frozen ds4py build --src "$PWD/.ds4/tree" --backend metal
DS4PY_HOME="$DS4PY_HOME" uv run --frozen ds4py check
```

On Linux with CUDA, run:

```bash
DS4PY_HOME="$DS4PY_HOME" tools/ds4-cuda.sh uv run --frozen ds4py build --src "$PWD/.ds4/tree" --backend cuda
DS4PY_HOME="$DS4PY_HOME" tools/ds4-cuda.sh uv run --frozen ds4py check
```

The build installs the library as `$DS4PY_HOME/lib/libds4.dylib` on macOS and
`$DS4PY_HOME/lib/libds4.so` on Linux. The `ds4py check` command checks the
native interface without opening a model.

### 4. Start the agent

Pax is the optional chat interface used by `--ui pax`. On macOS with Metal,
start an interactive Pax session with:

```bash
uv run --frozen satyrn-agent \
  --ui pax \
  --model "$TARGET_MODEL" \
  --lib "$DS4PY_HOME/lib/libds4.dylib" \
  --metal \
  --dflash on \
  --drafter "$DRAFTER_MODEL" \
  --think-budget 256 \
  --seed 1 \
  --read-only
```

On Linux with CUDA, start an interactive Pax session with:

```bash
tools/ds4-cuda.sh uv run --frozen satyrn-agent \
  --ui pax \
  --model "$TARGET_MODEL" \
  --lib "$DS4PY_HOME/lib/libds4.so" \
  --cuda \
  --ctx 4096 \
  --dflash off \
  --think-budget 256 \
  --seed 1 \
  --read-only
```

The CUDA example uses serial decoding and a 4096-token context to reduce device
memory use. Increasing `--ctx` also increases memory use. Replace `--ui pax`
with `--ui stock` to use the standard interface.

### 5. Fix common startup errors

1. If the agent reports `ModelFileError` for `ds4flash.gguf`, start it with the
   full launch command above. When you omit `--model`, the command looks for
   `ds4flash.gguf` in the current directory.
2. If the agent cannot open the native library, make sure that `DS4PY_HOME` has
   the value from step 3 in the same shell. Check for the library under
   `$DS4PY_HOME/lib`, and repeat the build if it is missing.
3. If a CUDA build or launch cannot load its tools or runtime libraries, run
   the command through `tools/ds4-cuda.sh` as shown above.
4. If devenv reports that `cccl`, `libnvvm`, or `cuda_crt` has an unfree
   license, the CUDA closure contains packages that are missing from the
   tracked allowlist. Create the ignored `devenv.local.yaml` file with this
   content:

   ```yaml
   nixpkgs:
     permitted_unfree_packages:
       - cuda_nvcc
       - cuda_cudart
       - cuda_cccl
       - cuda_compat
       - cuda_nvrtc
       - libcublas
       - cuda_sanitizer_api
       - cccl
       - libnvvm
       - cuda_crt
   ```

   The local list replaces the tracked list, so it must include both sets of
   package names. Run the CUDA command again after you save the file.

## Agent package

The package uses ds4-py companion APIs at merged main commit
`fb813a8eef1d5f2c444bedc84b5bc289e81eb7be` with the `agent` extra. This includes
merged ds4-py #73 cooperative speculative hooks and the earlier Pax lifecycle
runtime. Installing it registers 19 optional bindings through `ds4py.bindings`.
Rebuild the ds4 ABI manifest after installing or updating the package so the
new probes are recorded.

```python
from pathlib import Path

import satyrn_agent

model_dir = Path.home() / "models"
config = satyrn_agent.SatyrnConfig(
    dflash=satyrn_agent.DFlashMode.AUTO,
    drafter_path=model_dir / "dflash-Qwen3.8-27B-Q4_0.gguf",
    think_budget=satyrn_agent.ThinkBudgetConfig(max_tokens=256, bias=2.0),
)

with satyrn_agent.open(
    model_dir / "Qwen3.8-27B-Q4_K_M.gguf",
    config=config,
    lib="out/libds4.dylib",
    seed=1,
) as engine:
    session = engine.session()
    session.start_chat()
    session.append_user("Explain speculative decoding briefly.")
    events = list(session.run_round(max_tokens=64))
```

The first and only `session()` call applies native sampling defaults, explicit
overrides, the optional think hook, and one resolved `auto`/`on`/`off` decode
policy. It returns ds4-py's real `Session`. See `tests/e2e/README.md` for the
real patched-engine environment and acceptance commands.

For a JSON-shaped external configuration, use `config_from_dict(data)`. The
versioned contract is `schemas/satyrn-config.schema.json`; datamodel-code-generator
generates the TypedDict DTOs, and handwritten runtime validation converts them
to the frozen domain config without Pydantic models or TypeAdapter. The E2E
scenario config references the same production schema.

## Models

Use the two models together when DFlash speculative decoding is enabled. The
drafter proposes tokens, and the target verifies them before the engine
publishes them. If you set `dflash=DFlashMode.OFF` or omit `drafter_path`,
Satyrn uses the target without the drafter.

This exact pair is the validated configuration for dense qwen35 on Metal. It
combines a Q4_K_M target with a smaller Q4_0 drafter. In the recorded timing
case on an Apple M4 Max, speculative decoding took 1.034129 seconds and serial
decoding took 3.140691 seconds. The
[validation report](docs/reports/agent-package-validation.md#serialspeculative-speed)
records the 3.037x speedup and the test conditions.

`tests/e2e/corpus.json` pins the SHA-256 hash of each GGUF file.

| Role | Hugging Face repository | File | Revision | SHA-256 |
|---|---|---|---|---|
| Target | `lmstudio-community/Qwen3.8-27B-GGUF` | `Qwen3.8-27B-Q4_K_M.gguf` | `5a7da681f60570ab5b439a587e912d2e5eddb582` | `e00082f779fa385cee8c68a3ec8833a75778cc87272240b942f74e0b8243e520` |
| Drafter | `ggml-org/Qwen3.8-27B-GGUF` | `dflash-Qwen3.8-27B-Q4_0.gguf` | `a316ea527fde32c12487be7574e2db5ac2ad2a7e` | `0a994382adf17c720c9e5d4292f57344f3b445f058d3e9d5b0f601ae7d6ca3c4` |

The target is not the fine-tuned model in `satyrn-ai/Qwen3.8-27B-py3.15`.

## Qwen4-35B upstream migration

The native pin uses `antirez/ds4` commit
`f9d70f7b2b962523c4d93624d1ff1651153031df`. Core Qwen4-35B support now comes
from upstream instead of duplicate Satyrn patches. Use the upstream-tested
`Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf` artifact with its BF16 n-gram table.
The older `Qwen4-35B-A3B-Q4_K_M.gguf` stores Q5_0 n-grams and has a different
tensor layout; it is not a supported compatibility target after this migration.
Do not convert or substitute either artifact silently.

The reviewed artifact is `antirez/qwen4-35b-a3b-gguf` revision
`c62113c65a1619373b5da0e950ad2231e1f8192d`, size 66,253,568,128 bytes, with
SHA-256 `9f4ec1d7a5d00d838ff14ba914076367dd5fa9e58bcb502d0b958de1673ba956`.

The rebased native identities are Qwen4-35B=7, dense qwen35=8, and Bonsai25=9.
Qwen4 uses ds4-py's native thinking, sampling, and tool templates. Explicit
`--embedded-mtp` selects ds4-py's native `SpeculativeStep` only when the native
speculative symbol exists and draft capacity is greater than one; open
configured think-budget regions, raw/no-stream rounds, and capability misses
use plain decode. Satyrn's separate `--mtp on` and `/mtp on` external-draft
mode remains rejected for Qwen4. Bonsai keeps its separate tri-state `--mtp`,
and dense qwen35 keeps DFlash. See
`docs/reports/2026-12-18-qwen4-upstream-patch-retirement.md` for the per-patch
audit and current verification limits.

## Agent CLI and TUI

Launch `satyrn-agent` from the project whose `pyproject.toml` contains
`[tool.satyrn]`. Only the current directory is read. Project values override
the domain defaults, and explicit CLI values override the project:

```toml
[tool.satyrn]
dflash = "auto"
drafter_path = "/absolute/path/dflash-Qwen3.8-27B-Q4_0.gguf"
draft_tokens = 0
think_budget = { max_tokens = 512, bias = 2.0, close = "bias", until_first_write = false }

[tool.satyrn.sampling]
temperature = 0.0
top_k = 0
top_p = 1.0
min_p = 0.0
```

The path variables below come from [Run Satyrn Agent](#run-satyrn-agent):

```bash
uv run --frozen satyrn-agent \
  --model "$TARGET_MODEL" \
  --lib "$DS4PY_HOME/lib/libds4.dylib" \
  --metal --dflash on --drafter "$DRAFTER_MODEL" \
  --think-budget 256 --seed 1 --read-only
```

The Satyrn options are `--dflash auto|on|off`, `--drafter PATH`,
`--draft-tokens N`, `--think-budget N`, `--think-bias FLOAT`,
`--think-close bias|force`, `--think-until-first-write`,
`--no-think-until-first-write`, and `--no-think-budget`. ds4-py owns the generic
engine and sampling options, including `--top-k`. Explicit zero is preserved.
Drafter path and draft count are fixed at native open. Native think-mode options
remain independent of the think budget.

The `close` field defaults to `bias`, which keeps the existing soft logit bias.
Set `close = "force"` to force this closing sequence one token at a time after
the reply reaches `max_tokens` thinking tokens:

```text

Considering the limited time by the user, I have to give the solution based on the thinking directly now.
</think>
```

The `bias` value is unused when `close` is `force`. The `until_first_write`
field defaults to `false`. If it is `true`, a successful `write_file` or
`edit_file` call forces `</think>` as the first token of every later thought in
that agent run. The next user message starts with thinking allowed again. A
failed write does not trigger this behavior. Shell commands that write files
do not trigger it.

Use `/dflash [auto|on|off]` to query or change DFlash between prompts. Use
`/think-budget [<max_tokens> [bias]|off]` to query, replace, or disable the
budget. Use `/think-budget close bias|force` to change the close mode. Use
`/think-budget until-first-write on|off` to change first-write suppression. The
last two forms require an active budget. The query response shows both values.
The footer shows requested/resolved mode and committed acceptance,
for example `dflash: auto/on, accept 62.5% (10/16)`. `/new` and `/switch`
reset these controls and counters to startup values; fork retains them.
Standard `/save`, `/compact`, and other ds4-py commands use the same runtime.

There is no `--yolo` or tool-approval option. Tools execute under ds4-py's
unchanged tool-approval policy (ds4-py ADR 0002), with `--read-only` available
as a workspace limit.

Follow [Run Satyrn Agent](#run-satyrn-agent) to download both files and check
their SHA-256 hashes.

Do not download the drafter from the current `main` revision. `ggml-org`
updated `dflash-Qwen3.8-27B-Q4_0.gguf` on 2026-11-08. The new file has a
different SHA-256 hash and fails the corpus identity check. Revision
`a316ea527fde32c12487be7574e2db5ac2ad2a7e` contains the pinned drafter.

The example under *Agent package* passes the target path to
`satyrn_agent.open()`. It passes the drafter path through
`SatyrnConfig(drafter_path=...)`.

For the live acceptance tests, map the same files to these environment
variables:

```bash
export SATYRN_TEST_MODEL="$HOME/models/Qwen3.8-27B-Q4_K_M.gguf"
export SATYRN_TEST_DRAFTER="$HOME/models/dflash-Qwen3.8-27B-Q4_0.gguf"
```

See [tests/e2e/README.md](tests/e2e/README.md) for the other required inputs and
the test command.

### Project inputs and discovery policy

`RepoContext` loads workspace `AGENTS.md` and `CLAUDE.md` by default. The
`Skills` capability discovers `.agents/skills` and `.claude/skills` by default.
An eval or controlled run can make this policy explicit:

- `--no-context-files`: disable `RepoContext` and its instruction discovery.
- `--no-skills`: disable automatic skill discovery.
- `--skill PATH`: load one explicit skill directory below the project
  directory. Use it with `--no-skills` to load only the named directory.
- `--system-prefix TEXT`: prepend text to the agent's system instructions.
- `--extension PATH`: load one explicit Python capability extension below the
  project directory. The file must define
  `capabilities(project_dir: Path) -> Sequence[AbstractCapability]` and return
  Pydantic AI capabilities. The extension code runs with the agent's
  permissions, so review it with the case or project. No implicit extension
  discovery occurs.
- `--tool-allowlist NAMES`: expose only the comma-separated tool names. The
  default keeps every tool that the selected tool profile exposes. An empty or
  repeated name is a configuration error. The tool list stays fixed for the
  run. For example, `--tool-allowlist read_file,write_file,edit_file,run_command`
  exposes only the four simple file and shell tools.
- `--compaction-keep-recent-tokens N`: set the recent-context tail retained by
  automatic compaction to `N` tokens. The default keeps the ds4-py budget of
  `min(ctx // 10, 50000)` tokens. The value must be a positive integer smaller
  than the context window. The option requires `--context-strategy compaction`
  and is a configuration error with `--context-strategy rolling`. The value
  stays fixed for the run.
- `--record-model-profile`: record the effective context window, output limit,
  seed, sampling values, and thinking level in `configuration_effective`. The
  default is off and keeps the payload unchanged.
- `--completion-followups`: run a capped follow-up rule for non-interactive
  runs. Send `Continue.` up to three times after an empty reply, a printed tool
  call, or a printed `<tool_call>` block. Send `Continue.` once after a
  `finish_refused` event. Send one skip-questions prompt when the reply ends
  with `?`. The default is off. Interactive runs and `--ui pax` reject the
  option. `--prompt-sequence-file` applies the caps to each prompt.

Relative paths stay inside the project directory. An absolute path, a missing
path, or a path that leaves the project is a configuration error. Explicit
`--skill` and `--extension` paths work with `--no-skills` and
`--no-context-files`. The `minimum_remediations` capability hook applies these
inputs at runtime composition for both the stock and Pax frontends.

The extension implements the ds4-py `CapabilityAgentExtension` hook when that
seam exists. A pinned ds4-py without the seam uses the kept composition
fallback. Both paths apply the same inputs and emit the same events.

### Headless runs and eval metadata

The Satyrn Evals harness runs `satyrn-agent` without a terminal. From the
project directory, start one headless run with this command:

```bash
uv run --frozen satyrn-agent \
  --non-interactive --prompt "Explain this repository" \
  --model "$TARGET_MODEL" \
  --lib "$DS4PY_HOME/lib/libds4.dylib" \
  --metal --read-only
```

For an ordered prompt sequence in one session, replace the prompt with
`--prompt-sequence-file PATH`. ds4-py supplies this option through the shared
parser. The file is a JSON list of non-empty strings. Each string must contain
at least one non-whitespace character and must not contain a NUL character,
because the engine takes the text as a C string. The prompts run in order in
one session, and the first non-zero exit code stops the sequence. The option
requires `--non-interactive` and cannot be combined with `--prompt` or
`--prompt-file`. With `--ui pax`, it runs each prompt in one Pax conversation
when the installed ds4-py Pax launcher provides sequence support. You can
combine it with `--prefix-file` and `--trace` in stock mode. stdout holds only the answers, with no
separator between them, so one answer can span several lines. A failing prompt
prints its position to stderr. Each prompt writes one `run_start`/`run_end`
pair to the session event log.

ds4-py writes the event log of a session as JSON Lines at
`$DS4PY_HOME/sessions/<session-id>/events.jsonl`. When `DS4PY_HOME` is empty or
unset, ds4-py uses `~/.ds4py/sessions/<session-id>/events.jsonl`. Each line
holds one event with the keys `ts`, `kind`, `session_id`, `run_id`, and
`payload`. A tool event line also has a `conversation_id` key.

### Minimum remediation arm

The plain agent arm is the default and has no deterministic guardrails. For an
eval comparison, add `--remediations minimum`. This separate arm adds three
prompt instructions from the Mellum Worker baseline (spec-driven Python
developer role, read the project layout from the spec, and verify every
requirement and test before completion). It also adds a tool guardrail:

- Block a shell command that starts a live server in the foreground or the
  background, and block a loopback `curl`, `wget`, `http`, or `xh` probe. The
  refusal points at `starlette.testclient.TestClient` for in-process checks.
- Bound each `run_command` and `bash` call to a 60-second timeout. A missing
  timeout keeps the baseline 30-second default; a larger timeout is clamped to
  60 seconds.

The arm uses the same engine, model, workspace, and project notes as the plain
arm. It is selected only with the explicit CLI flag.

`satyrn-agent` adds these event kinds to this log:

- `configuration_effective`: one line after runtime composition. The payload
  has the remediation mode (`remediations`), the `context_files` and `skills`
  booleans, and the relative `skill_paths` and `extension_paths`. When
  `--tool-allowlist` is selected, the payload also has the `tool_allowlist`
  list. When `--compaction-keep-recent-tokens` is selected, the payload also
  has the `compaction_keep_recent_tokens` integer. When `--record-model-profile`
  is selected, the payload also has the `model_profile` object with the
  effective model settings. When `--completion-followups` is selected, the
  payload also has the `completion_followups` object with the caps and prompt
  text. Each field is absent when its option is not selected.
- `completion_check`: one line after each agent reply when
  `--completion-followups` is selected. The payload has `reason`, one of
  `complete`, `empty_reply`, `refused_finish`, or `question`.
- `completion_followup`: one line when a follow-up prompt is sent. The payload
  has `reason`, `prompt`, and the one-based `count` for that reason.
- `capability_registered`: one line for each capability in the final runtime
  composition. The payload has the capability identifier, the class name
  (`capability_type`), and whether Pax receives the capability (`hosted`).
- `guardrail_block`: one line when a guard blocks a tool call. The payload has
  the `guardrail` id, the `tool`, and the refusal `reason`.
- `guardrail_replace`: one line when a guard replaces tool arguments. The
  payload has the `guardrail` id, the `tool`, the changed `fields`, and the
  `intervention`. The value is `timeout_replace` when the timeout changed.
- `model_usage`: one line after each model request. The payload has `step_index`
  and `usage`. The `usage` object has the keys `input`, `output`, and
  `totalTokens`.
- `offload_evidence`: one line when the first run starts on an accelerator
  backend. The payload has `backend`, `gpu`, `model`, and `offload_state`.
  `model` is the file name of the model file. For the `metal` backend, `gpu` is
  `Apple Metal GPU`. For the `cuda` backend, `gpu` is the model name in
  `/proc/driver/nvidia/gpus/*/information`, or `NVIDIA CUDA GPU` if the driver
  gives no name. `offload_state` is always `full`. The value of `offload_state`
  comes from the backend name. It is not a measurement of the memory that the
  device holds.

ds4-py adds these event kinds to the same log:

- `run_start` and `run_end` for each turn, and `model_step` for each model step.
- `FunctionToolCallEvent` and `FunctionToolResultEvent` for each tool call and
  its result. For a tool call that failed, `payload.part.outcome` is `retried` or
  `failed`, and `payload.part.content` holds the error text.
- `before_compact`, `compacted`, and `compaction_finished` for compaction.

A sandboxed process cannot read the native library from the host. Give the
library path to the process in one of two ways:

- Add `--lib PATH` to the `satyrn-agent` command. The option applies to that run.
- Set `DS4_LIB` to the path in the environment of the process. ds4-py reads
  `DS4_LIB` when the command has no `--lib` option.

When you give neither one, ds4-py opens `$DS4PY_HOME/lib/libds4.dylib` on macOS
and `$DS4PY_HOME/lib/libds4.so` on Linux.

## Bonsai 2.5 artifacts

Use revision `28a7093cc25bc151cc2b284c5570f12ce343fdcf` of
`prism-ml/Ternary-Bonsai-2.5-27B-GGUF`. Download only the artifact for the
selected backend (Q2_0 is the graph-correctness scaffold, not a product
fallback):

| Backend / use | File | SHA-256 |
| --- | --- | --- |
| correctness scaffold | `Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf` | `b0f83de8481c3200c529aef5fb495dbfedf2a4a3f017f7a3ea0a69c67be1d306` |
| Metal product | `Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf` | `ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23` |
| CUDA product | `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` | `e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431` |

```bash
export BONSAI_REVISION=28a7093cc25bc151cc2b284c5570f12ce343fdcf
export BONSAI_FILE=Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf
curl --fail --location --continue-at - \
  "https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/resolve/$BONSAI_REVISION/$BONSAI_FILE" \
  --output "$HOME/models/$BONSAI_FILE"
echo 'ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23  '"$HOME/models/$BONSAI_FILE" | shasum -a 256 -c -
```

Bonsai support is text-only: vision, mmproj, image and PDF inputs are excluded.
The loader preserves the metadata context limit of 262144, but there is no
live 262K-context performance or capacity guarantee. Use the recorded practical
context for the host and check available memory before a live run.

## Bonsai 2.5 on Metal

The Metal demo configuration runs the pinned PQ2_0 MTP artifact
`Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf` at model revision
`28a7093cc25bc151cc2b284c5570f12ce343fdcf`
(SHA-256 `ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23`).
Built-in MTP AUTO resolves one draft token and `p_min=0.6`. The native and
Satyrn gates cover ordinary MTP-off decoding, deterministic MTP-on decoding,
two-row verification and the live session controls.

Build the patched library and run the live fixture from the native source
directory, because Metal loads its shader sources at runtime:

```bash
export REPO="$PWD"
devenv shell -- uv run --frozen ds4py build --src "$REPO/.ds4/tree" \
  --backend metal --out "$REPO/.ds4/live-metal"
export BONSAI25_BACKEND=metal
export BONSAI25_MODEL=/path/to/Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf
export BONSAI25_CONTEXT=8192
export SATYRN_TEST_LIB="$REPO/.ds4/live-metal/libds4.dylib"
cd "$REPO/.ds4/tree"
uv run --frozen --project "$REPO" pytest \
  "$REPO/tests/e2e/live/test_bonsai25_mtp.py" -q
```

Use the pinned Qwen target and drafter for the separate Qwen Metal regression.
That regression is not implied by Bonsai acceptance; see the validation report
for its current hardware assignment.
### Experimental Pax frontend

The stock prompt-toolkit interface remains the default. Opt in to Pax explicitly
with `--ui pax`; Satyrn uses the same project settings, CLI precedence, native
engine configuration, and runtime controls as the stock frontend. Follow
[Run Satyrn Agent](#run-satyrn-agent) for complete Metal and CUDA launch
commands.

For one headless prompt, add `--non-interactive --prompt "Explain this
repository"`, or replace the prompt with `--prompt-file PATH`. Interactive Pax
sessions do not accept an initial prompt; the launcher rejects `--prompt` and
`--prompt-file` unless `--non-interactive` is present.

A headless prompt sequence, `--non-interactive --prompt-sequence-file PATH`,
runs every prompt in order in one conversation and stops at the first failure.
A single headless prompt replaces the launcher process; a sequence keeps the
parent so ds4-py can run each prompt, and requires a ds4-py Pax launcher with
sequence support. An older launcher is refused instead of silently running only
the first prompt.

Pax provides `/dflash`, `/mtp`, and `/think-budget` with the same query and update
forms as the stock commands. Its status row reports DFlash requested/resolved
mode and acceptance metrics. MTP status follows the stock visibility rule: it is
hidden for an inactive automatic Qwen configuration and shown for Bonsai or an
explicitly selected or active MTP policy.

Pax starts with fresh conversation history and does not import existing stock
sessions. Use Pax's `/resume` command to continue a Pax conversation.
Configuration, Pax history, and native save records live under
`${XDG_CACHE_HOME:-$HOME/.cache}/ds4py/pax`. Set `DS4_PAX_HOME` to use another
location. The launcher uses Pax's minimal profile and disables automatic session
naming, code mode, and speculative code mode so another agent cannot share the
one native session.

The Pax frontend rejects `--trace`, `--prefix-file`,
`--trust-project-settings`, and rolling context paging, including
`--context-strategy rolling`, `--context-token-budget`, and
`--context-trim-to`. It supports one
native session at a time without background execution. Pax remains experimental
and opt-in; omit `--ui` or use `--ui stock` for the standard interface.

## Bonsai 2.5 on CUDA

The CUDA demo configuration runs the pinned PTQ1_0 MTP artifact
`Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf`
(SHA-256 `e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431`)
through the patched engine with built-in MTP. The consumer/Ampere default is
explicit `3` draft tokens and `p_min=0`; unmodified CUDA AUTO still resolves
`3/0.1`. The weights are loaded host-mapped on a 12 GiB card, so the live
default-context gate (`ctx=100000`) needs roughly `8.4 GiB` of free device
memory: the `5.80 GiB` model plus the `6.11 GiB` KV and `1.09 GiB` buffers do
not fit resident alongside a desktop GPU consumer. Close other GPU users before
running it.

```bash
export SATYRN_TEST_LIB="$PWD/.ds4/lib-cuda/libds4.so"
export BONSAI25_MODEL=/path/to/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf
export BONSAI25_BACKEND=cuda
export BONSAI25_MTP_P_MIN=0
tools/ds4-cuda.sh uv run --frozen pytest tests/e2e/live/test_bonsai25_mtp.py -q
```

The live Bonsai file uses its own fixture and `BONSAI25_*` variables; it never
falls back to the Qwen `SATYRN_TEST_MODEL` / `SATYRN_TEST_DRAFTER` inputs. See
[tests/e2e/README.md](tests/e2e/README.md) for the native harness, sanitizer
profile and supported-state controls. The recorded CUDA and Metal functional
acceptance gates pass, and so does the pinned Qwen Metal live regression on the
Mac Studio. The full-support claim still waits on the datacenter/Blackwell CUDA
AUTO live gate, which needs matching hardware.

## Bonsai 2 9B on Metal and CUDA

The Bonsai 2 9B target uses two pinned artifacts from
`prism-ml/Ternary-Bonsai-2-9B-gguf` at revision
`82265ccc78ddaac4700286a35e9badcc32376dd9`: `Ternary-Bonsai-2-9B-PQ2_0.gguf`
on Metal (2,416,851,840 bytes, SHA-256
`7a89ab48f5038c704480f60781f9b8d4035351f5f6beb7d11fad80001fde23f9`) and
`Ternary-Bonsai-2-9B-PTQ1_0.gguf` on CUDA (1,997,486,976 bytes, SHA-256
`3561df7ac7d26a71ffa991ac2db740b10841c3a350aa2676ccd3ff5d428b4e8b`). It is a
distinct `qwen35` profile with a block-4096 Hadamard transform and widths
4096/12288, supported on Metal (PQ2_0) and CUDA (PTQ1_0). It uses
serial decoding with no MTP or DFlash, no vision, no `reasoning_effort`, and
no Q2_0 runtime fallback; Metal accepts only PQ2_0 and CUDA only PTQ1_0. The
accepted 20,480-context memory target is 3.1 GB, with up to 3.5 GB allowed
and recorded explicitly.

Download and hash-check the artifact:

```bash
export BONSAI2_9B_PQ2_0="$HOME/models/Ternary-Bonsai-2-9B-PQ2_0.gguf"
uvx --from huggingface-hub hf download \
  prism-ml/Ternary-Bonsai-2-9B-gguf Ternary-Bonsai-2-9B-PQ2_0.gguf \
  --revision 82265ccc78ddaac4700286a35e9badcc32376dd9 \
  --local-dir "$(dirname "$BONSAI2_9B_PQ2_0")"
printf '%s  %s\n' \
  '7a89ab48f5038c704480f60781f9b8d4035351f5f6beb7d11fad80001fde23f9' "$BONSAI2_9B_PQ2_0" \
  | shasum -a 256 -c -
```

Build the reconstructed Metal library with `ds4-sync --model qwen35` and:

```bash
devenv shell -- uv run --frozen ds4py build --src "$PWD/.ds4/tree" \
  --backend metal --out "$PWD/.ds4/ds4py/lib"
```

Then start Pax with the 9B model:

```bash
DS4PY_HOME="$PWD/.ds4/ds4py" uv run --frozen satyrn-agent \
  --ui pax --model "$BONSAI2_9B_PQ2_0" \
  --lib "$PWD/.ds4/ds4py/lib/libds4.dylib" \
  --metal --ctx 20480 --seed 1 --read-only
```

For CUDA, the pinned artifact is `Ternary-Bonsai-2-9B-PTQ1_0.gguf`
(1,997,486,976 bytes, SHA-256
`3561df7ac7d26a71ffa991ac2db740b10841c3a350aa2676ccd3ff5d428b4e8b`) from
the same repository and revision. Download and hash-check it:

```bash
export BONSAI2_9B_PTQ1_0="$HOME/models/Ternary-Bonsai-2-9B-PTQ1_0.gguf"
uvx --from huggingface-hub hf download \
  prism-ml/Ternary-Bonsai-2-9B-gguf Ternary-Bonsai-2-9B-PTQ1_0.gguf \
  --revision 82265ccc78ddaac4700286a35e9badcc32376dd9 \
  --local-dir "$(dirname "$BONSAI2_9B_PTQ1_0")"
printf '%s  %s\n' \
  '3561df7ac7d26a71ffa991ac2db740b10841c3a350aa2676ccd3ff5d428b4e8b' "$BONSAI2_9B_PTQ1_0" \
  | shasum -a 256 -c -
```

Build the CUDA library with
`tools/ds4-cuda.sh uv run --frozen ds4-check --model qwen35 --build --backend cuda`
and run the live fixture with `BONSAI2_9B_BACKEND=cuda` and
`BONSAI2_9B_MODEL="$BONSAI2_9B_PTQ1_0"`.

The live fixture is environment-gated and uses `BONSAI2_9B_BACKEND=metal|cuda`,
`BONSAI2_9B_MODEL`, `SATYRN_TEST_LIB`, and optional
`BONSAI2_9B_CONTEXT` (default 20480). See
[tests/e2e/README.md](tests/e2e/README.md) for the acceptance command.

Recorded live evidence on macOS 27.3 / Apple M5 Max: the reconstructed Metal
build and the 7-test live fixture pass at context 20480 with the pinned
PrismML `prism-b12389-d9963a7` reference tokens (zero token mismatches). The
unified-memory budget at `ctx=20480` is 3.08 GiB planned (KV 0.63 GiB +
buffers 0.21 GiB + model 2.24 GiB), within the 3.1 GiB target; the clean
file-backed model mapping is separate from process RSS/footprint. Full
Python/Satyrn probe peak is 430 MB max RSS / 1255 MB footprint. On RunPod
RTX 4090 with CUDA 12.8.1, the PTQ1_0 live fixture also passes 7 tests in
50.68s with zero reference token mismatches; planned CUDA memory at
`ctx=20480` is 2.69 GiB and the RTX 4090 spot benchmark measured 3863 tok/s
prefill and 199 tok/s generation. The exact reference captures, memory
accounting, CUDA evidence, gate results, and limitations are in
[docs/reports/bonsai-2-9b-validation.md](docs/reports/bonsai-2-9b-validation.md).

## Layout

- `src/satyrn_agent/` — typed downstream engine factory, optional native
  adapter, DFlash decode step, and runtime capabilities.
- `patches/` — the ds4 patch series against `antirez/ds4` at the commit in
  `upstream.pin`. Split into `common/` plus one directory per model; apply
  `common/` first, then model directories in name order.
- `tools/` — the Bash patch-series tools (`ds4-sync`, `ds4-export`,
  `ds4-check`) and their shared library.
- `docs/specs/2026-10-24-ds4-patch-series-design.md` — the governing design,
  including the §6 workflow and the migration plan.
- `.ds4/` — gitignored scratch trees (upstream cache, editable tree, pristine
  check clones, export candidates) materialized by the tools.
- `upstream.pin` — the pinned upstream URL and commit.

## Develop

devenv provides the toolchain (C, Python + uv from Nix) and registers the
three tool entry points. After cloning:

```
direnv allow    # or: devenv shell
```

See [docs/development.md](docs/development.md) for locked Python dependencies,
the prek quality gate, ShellCheck, and portable regression tests.

The commands below are available inside the devenv shell and through
`devenv shell -- <command>`.

### Sync, edit, export

```
ds4-sync --common-only          # or --model NAME, or omit to materialize every model
# edit the checked-out tree under .ds4/tree
ds4-export                      # regenerate the owned patch directory
```

`ds4-sync` materializes `.ds4/tree` from the pinned upstream and applies the
selected patch target. `ds4-export` regenerates the owned patch directory from
the linear commits recorded in the tree; it refuses dirty or unexported work
unless `--force`.

### Check

```
ds4-check                       # common + every model prefix from pristine clones
ds4-check --model NAME          # a single target
```

`ds4-check` reconstructs each selected target from a pristine clone of the
pinned upstream. Run it before committing patch changes.

### Build

For an ordinary agent build, follow [Run Satyrn Agent](#run-satyrn-agent). It
uses the ds4-py dependency pinned in `pyproject.toml`, so no external ds4-py
checkout is required.

When you develop the patch series, use `ds4-check --build` to reconstruct and
build every checked target. Run it through uv so it can find the pinned ds4py
executable:

```bash
uv run --frozen ds4-check --build
```

For a CUDA build, run:

```bash
tools/ds4-cuda.sh uv run --frozen ds4-check --build --backend cuda
```

The check command runs `ds4py build --src <tree>` for each checked tree, with
the Metal backend on macOS and the CPU backend elsewhere. You can also set
`DS4_CHECK_BACKEND=cuda` to select CUDA. The backend is a request, not an
inference from `PATH`. The tool builds every target, and an ambient `nvcc` must
not retarget an unrelated build.

When you develop ds4-py itself, select an external checkout with
`DS4PY_PROJECT`, install its environment, and expose its `ds4py` command before
running the build or release gate:

```bash
export DS4PY_PROJECT=/path/to/ds4-py
devenv shell -- env -u UV_PROJECT_ENVIRONMENT uv sync --project "$DS4PY_PROJECT"
devenv shell
export PATH="$DS4PY_PROJECT/.venv/bin:$PATH"
```

Record the external checkout's commit and library identity separately from
live-model evidence.

### Model-backed end-to-end gate

`tests/ds4_e2e_test.sh` is the local release gate that exercises the
migrated implementation against a real dense qwen35 model. It first reads the
GGUF metadata and requires `general.architecture=qwen35`, then materializes
the full tree into an isolated `.ds4/e2e` scratch area (never the developer's
`.ds4/tree`), runs pristine checks, builds the library through ds4-py, checks
its ABI/load, verifies live sync plans and restore, and compares deterministic
raw generation (temp 0, seed 1, fixed token limit) between `ds4py raw` and
`ds4-agent --raw`. It is read-only with respect to the tracked patches.

```
export DS4PY_PROJECT=/path/to/ds4-py
export DS4_TEST_MODEL=/path/to/dense-qwen35.gguf
devenv shell -- bash tests/ds4_e2e_test.sh
```

`DS4PY_PROJECT` selects an external ds4-py checkout; the script puts
`$DS4PY_PROJECT/.venv/bin` on `PATH` (install it with `devenv shell -- env -u
UV_PROJECT_ENVIRONMENT uv sync --project "$DS4PY_PROJECT"` as described under
*Build*). `DS4_TEST_MODEL` may be absolute or relative; the script canonicalizes
it before any materialization. It must point at a dense qwen35 GGUF whose
`general.architecture` metadata is exactly `qwen35`. Ubuntu CI continues to run
only the no-model shell suite and CPU builds; this model-backed gate is run
explicitly on a machine with the model available.
