# Satyrn Agent quickstart design

## Goal

Give a new developer one path from a fresh clone to an interactive Satyrn Agent session. The quickstart will use the validated Qwen3.8 target model and its DFlash drafter. DFlash is the decoding mode in which the drafter proposes tokens and the target model verifies them.

The change affects documentation only. It does not change the command-line interface, the native build, or model support.

## Audience and scope

The reader has cloned `satyrn-agent` and wants to run the agent. The reader does not need to understand the patch-series workflow first.

The quickstart will cover macOS with Metal and Linux with CUDA. It will state the current validation limits. Metal has the recorded Qwen DFlash acceptance results. CUDA has recorded Qwen serial coverage, but this documentation work will not claim new live DFlash acceptance.

The existing model identity tables, Pax behavior notes, patch-series guide, and live test guide remain available as advanced material.

## README structure

Add `Run Satyrn Agent` near the top of `README.md`, before the package and patch-series details. The section contains these steps:

1. Install and enter the repository environment with devenv and uv.
2. Download the pinned target and drafter models with the Hugging Face CLI through `uvx`. This avoids a second Python environment and a separate global tool installation.
3. Check both model files against their pinned SHA-256 hashes.
4. Materialize only the `qwen35` patched source tree with `ds4-sync --model qwen35`.
5. Build the native library with the ds4-py package pinned in `pyproject.toml`. Set `DS4PY_HOME` to `$PWD/.ds4py` so the library has a stable path.
6. Check the native interface with `ds4py check`. This check does not open a model.
7. Start the stock interface or the optional Pax interface with complete commands for the selected backend. Pax is the optional chat interface used by `--ui pax`.
8. If startup fails, use the troubleshooting entries for a missing model, a missing library, and an unavailable backend.

The Linux commands use `tools/ds4-cuda.sh` for the build, native interface check, and agent launch. This supplies the pinned CUDA toolchain and runtime environment.

The launch commands name the model, drafter, library, and backend explicitly. They use these paths:

```text
Target model:  $HOME/models/Qwen3.8-27B-Q4_K_M.gguf
Drafter model: $HOME/models/dflash-Qwen3.8-27B-Q4_0.gguf
macOS library: $PWD/.ds4py/lib/libds4.dylib
Linux library: $PWD/.ds4py/lib/libds4.so
```

The troubleshooting section explains that an omitted `--model` makes the command look for `ds4flash.gguf` in the current directory.

## Remove contradictory guidance

Replace the model download commands later in the README with a link to the quickstart. Keep the model identity table and revision warnings in `Models`.

Replace the Pax example that contains an unexplained library placeholder with a link to the quickstart. Keep the Pax command, session, configuration, and restriction notes in `Experimental Pax frontend`.

Update `Build` so the pinned ds4-py dependency is the normal build path. Describe an external ds4-py checkout only as an option for ds4-py development. Update the related paragraph in `docs/development.md` so it does not say that every build requires an external checkout.

Keep `ds4-check --build` in the contributor workflow for rebuilding every checked patch target. The quickstart uses `ds4-sync` and `ds4py build` directly because a new user needs only the final `qwen35` tree.

## Verification

Do not add automated tests for documentation text. Use direct verification instead:

- Run the Linux CUDA build and native interface check in the isolated worktree without downloading the models.
- Check the `satyrn-agent` and `ds4py build` command syntax against their help output.
- Run the complete prek static gate and `git diff --check`.
- Read the quickstart in order and make sure that each command uses only variables and paths introduced by an earlier step.

Do not claim live model parity from these checks. The model-backed acceptance guides remain the place for that evidence.
