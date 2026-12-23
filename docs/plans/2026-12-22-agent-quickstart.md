# Satyrn Agent Quickstart Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give a new developer a complete path from a fresh clone to a stock or Pax Satyrn Agent session on macOS Metal or Linux CUDA.

**Architecture:** Put the user-facing path near the top of `README.md` and keep advanced model, Pax, and patch-series material later in the document. Use the ds4-py package pinned in `pyproject.toml` for normal builds and reserve an external ds4-py checkout for ds4-py development.

**Tech Stack:** Markdown, devenv, uv, `uvx`, ds4-py, `tools/ds4-cuda.sh`, prek.

**Spec:** `docs/specs/2026-12-22-agent-quickstart-design.md`

## Global Constraints

- Change documentation only. Do not change the CLI, native source, patch series, dependencies, or model support.
- Set `DS4PY_HOME="$PWD/.ds4/ds4py"` as a shell variable for the normal build. Pass it only to build and check commands so stock-interface session storage stays in its normal user directory. The library paths are `$DS4PY_HOME/lib/libds4.dylib` on macOS and `$DS4PY_HOME/lib/libds4.so` on Linux under the ignored `.ds4` directory.
- Use the ds4-py package pinned in `pyproject.toml` for the quickstart. Do not require a second checkout.
- Use `tools/ds4-cuda.sh` for the CUDA build, native interface check, and agent launch.
- Use the pinned Qwen3.8 target identity on both backends and the DFlash drafter identity only for Metal. Do not substitute artifacts or revisions.
- State that Qwen DFlash currently requires Metal. Use serial decoding with `--dflash off`, no drafter, and `--ctx 4096` for the CUDA example. Metal has the recorded Qwen DFlash acceptance results, and CUDA has recorded Qwen serial coverage.
- Do not add automated tests for documentation text. Use command checks, a reader audit, and the existing static gate.
- Run all repository commands from the root of the `docs/agent-quickstart` worktree.

## Review Focus

- A fresh shell has no `hf` executable. Task 1 uses `uvx --from huggingface-hub hf`, and Task 2 checks that command's help output.
- A user launches without `--model` and gets the `ds4flash.gguf` error. Task 1 includes complete model arguments and a troubleshooting entry, then audits the result.
- A user builds a library but cannot find it. Task 2 builds with `DS4PY_HOME` and requires the documented library path to exist.
- A user runs CUDA outside the pinned toolchain. Task 1 wraps every CUDA native command, and Task 2 executes those wrapped commands.
- A reader finds contradictory checkout requirements or validation claims. Task 2 searches the edited docs and audits each remaining claim.

---

### Task 1: Add the User Quickstart and Remove README Duplication

**Files:**
- Modify: `README.md`

**Interfaces:**
- Consumes: The model identities and checksums in the existing `Models` section and the backend options exposed by `satyrn-agent --help`.
- Produces: A `Run Satyrn Agent` section that defines `MODEL_DIR`, `TARGET_MODEL`, `DRAFTER_MODEL`, and `DS4PY_HOME` for its own commands. Later sections link to this quickstart instead of repeating download and launch commands.

- [ ] **Step 1: Add the complete quickstart near the top of `README.md`**

Place `Run Satyrn Agent` before `Agent package`. Use ordered subsections that introduce each fact before the command that needs it:

1. Enter the environment with `devenv shell` and run `uv sync --frozen`.
2. Define `MODEL_DIR="$HOME/models"` and `TARGET_MODEL`. Download the pinned target with `uvx --from huggingface-hub hf download`, retaining its repository, filename, and revision from the existing model block. For Metal only, define `DRAFTER_MODEL` and download its pinned artifact.
3. Retain the existing SHA-256 values and require each downloaded file to report `OK`.
4. Set `DS4PY_HOME="$PWD/.ds4/ds4py"` as a shell variable and run `ds4-sync --model qwen35`. Pass the variable only to build and check commands.
5. For Metal, run:

   ```bash
   DS4PY_HOME="$DS4PY_HOME" uv run --frozen ds4py build --src "$PWD/.ds4/tree" --backend metal
   DS4PY_HOME="$DS4PY_HOME" uv run --frozen ds4py check
   ```

6. For CUDA, run:

   ```bash
   DS4PY_HOME="$DS4PY_HOME" tools/ds4-cuda.sh uv run --frozen ds4py build --src "$PWD/.ds4/tree" --backend cuda
   DS4PY_HOME="$DS4PY_HOME" tools/ds4-cuda.sh uv run --frozen ds4py check
   ```

7. Name the resulting library path for each platform. Explain that `ds4py check` checks the native interface without opening a model.
8. Give one complete Pax launch command per platform. Both commands include `--model "$TARGET_MODEL"`, `--think-budget 256`, `--seed 1`, `--read-only`, and the platform library path. The Metal command includes `--metal`, `--dflash on`, and `--drafter "$DRAFTER_MODEL"`. The CUDA command includes `--cuda`, `--ctx 4096`, and `--dflash off`, with no drafter. Prefix the Linux command with `tools/ds4-cuda.sh`. Tell the reader to replace `--ui pax` with `--ui stock` for the standard interface.
9. State that Qwen DFlash requires Metal. Describe the Metal DFlash and CUDA serial acceptance results without presenting CUDA DFlash as supported.
10. Add troubleshooting entries for the missing `ds4flash.gguf` default model, a missing library under `$DS4PY_HOME/lib`, and CUDA commands run without `tools/ds4-cuda.sh`.

- [ ] **Step 2: Replace duplicated README instructions with links**

In `Models`, retain the identity table, pinned revision warning, and test environment variables. Replace the user download and checksum block with a link to `Run Satyrn Agent`.

In `Experimental Pax frontend`, replace the launch example that contains `/absolute/path/to/libds4.dylib` with a link to the quickstart. Retain the Pax headless-prompt, command, status, history, storage, and restriction notes.

- [ ] **Step 3: Audit command syntax and README structure**

Run:

```bash
uv run --frozen satyrn-agent --help
uv run --frozen ds4py build --help
rg -n 'hf download|/absolute/path/to/libds4|ds4flash\.gguf|DS4PY_HOME|tools/ds4-cuda\.sh' README.md
```

Expected: The help output includes `--model`, `--lib`, `--metal`, `--cuda`, `--dflash`, `--drafter`, and `--ui {stock,pax}`. The ds4py help includes `--src` and `--backend`. The README search shows model downloads only in the quickstart, no library placeholder, `ds4flash.gguf` only in troubleshooting, and the CUDA wrapper on every CUDA native command.

- [ ] **Step 4: Read the quickstart as a new user**

Read from the repository title through the first launch command. Make sure that each command uses only variables introduced earlier, every downloaded model file is checked before use, each backend has a build and launch command, and no step requires patch-series knowledge.

Expected: A reader can select one platform and follow the steps without reading later sections.

- [ ] **Step 5: Commit the README quickstart**

```bash
git add README.md
git commit -m "docs: add Satyrn Agent quickstart"
```

### Task 2: Align Contributor Builds and Verify the Documented CUDA Path

**Files:**
- Modify: `README.md`
- Modify: `docs/development.md`

**Interfaces:**
- Consumes: The `Run Satyrn Agent` commands and shell variables produced by Task 1.
- Produces: One normal build path for users and a distinct optional path for contributors who develop ds4-py itself.

- [ ] **Step 1: Rewrite the contributor build guidance**

In `README.md` under `Build`, identify the pinned ds4-py dependency as the normal build path and link to the quickstart. Use `uv run --frozen ds4-check --build` as the contributor command that rebuilds every checked patch target. Show `tools/ds4-cuda.sh uv run --frozen ds4-check --build --backend cuda` for CUDA. Describe `DS4PY_PROJECT` and an external checkout only when developing ds4-py itself. Remove the statement that ds4-py is not a dependency of this repository.

In `docs/development.md`, make the same distinction. Keep the links to the README patch workflows and retain any special external-checkout requirement belonging to the model-backed release gate. Do not imply that the release gate's external checkout is required for an ordinary agent build.

- [ ] **Step 2: Search for contradictory guidance**

Run:

```bash
rg -n 'DS4PY_PROJECT|not a dependency|external ds4-py|recorded.*DFlash|validated.*CUDA|CUDA.*validated' README.md docs/development.md
```

Expected: External-checkout instructions are limited to ds4-py development and the release gate that explicitly needs them. No edited sentence claims live CUDA DFlash acceptance.

- [ ] **Step 3: Execute the quickstart's CUDA source and build commands**

From the worktree root, run:

```bash
DS4PY_HOME="$PWD/.ds4/ds4py"
devenv shell -- ds4-sync --model qwen35
DS4PY_HOME="$DS4PY_HOME" tools/ds4-cuda.sh uv run --frozen ds4py build --src "$PWD/.ds4/tree" --backend cuda
DS4PY_HOME="$DS4PY_HOME" tools/ds4-cuda.sh uv run --frozen ds4py check
test -e "$DS4PY_HOME/lib/libds4.so"
```

Expected: `ds4-sync` materializes `.ds4/tree`, the build prints an installed library path under `$DS4PY_HOME/lib`, `ds4py check` exits zero, and `test -e` succeeds. Do not download either model for this check.

If a command exposes a documentation error, correct the affected command or explanatory sentence in `README.md` or `docs/development.md`. If the native build itself fails, report the failure separately from the documentation result.

- [ ] **Step 4: Check the model download front end**

Run:

```bash
uvx --from huggingface-hub hf download --help
```

Expected: The command exits zero and shows the `--revision` and `--local-dir` options used by the quickstart. Do not run the model downloads.

- [ ] **Step 5: Run the static verification gate**

Run:

```bash
devenv shell -- uv run --frozen prek run --all-files --show-diff-on-failure
git diff --check
```

Expected: Every prek hook passes and `git diff --check` prints no errors. Documentation text has no new automated test because direct command and reader checks provide the relevant evidence.

- [ ] **Step 6: Perform the final reader and scope audit**

Read the changed sections in `README.md` and `docs/development.md`. Make sure that the quickstart remains self-contained, advanced links still have surrounding context, all CUDA native commands use the wrapper, and no runtime or dependency file changed.

Run:

```bash
git status --short
git diff --stat
```

Expected: Only `README.md` and `docs/development.md` appear in the uncommitted diff. No model files or native build outputs appear in Git status. The design and plan remain as earlier commits on the branch.

- [ ] **Step 7: Commit the aligned build guidance and any command corrections**

```bash
git add README.md docs/development.md
git commit -m "docs: clarify native library builds"
```
