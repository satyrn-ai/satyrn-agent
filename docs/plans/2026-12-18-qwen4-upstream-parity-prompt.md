# Qwen4 Upstream Parity Implementation Prompt

> Give this prompt directly to an implementation agent. Split the work across the two repositories into pull requests that reviewers can assess independently.

## Request

Move the core Qwen4-35B-A3B implementation from the duplicate native patches in `satyrn-ai/satyrn-agent` to `antirez/ds4` upstream. Also make ds4-py and Pax support the upstream Qwen4 embedded MTP, thinking controls, Qwen4-specific sampling, and native chat and tool templates.

Use upstream for the core Qwen4 features. Limit Satyrn to dense qwen35, DFlash, Bonsai, and custom optimizations with measured benefits.

Do not treat an upstream pin update or a new `--mtp` flag as completion. Make sure that speculative decoding, stop and tool boundary rewinds, presence penalties, tool-role rendering, and save and resume behavior work.

---

## Target Repositories

### satyrn-agent

- GitHub: `https://github.com/satyrn-ai/satyrn-agent`
- Expected local path: `/Volumes/WD_Black_SN8100/work/satyrn-agent`
- Source of truth for native patches: `patches/common/` and `patches/qwen35/`
- Upstream pin: `upstream.pin`
- Current pin: `5379c1c9ac315f1540371b06a3db88491d4059ff`
- Main Qwen4 patch range: `patches/qwen35/0019` through `0055`
- Later Bonsai patch range: `0056` through `0102`
- Patch tools: `tools/ds4-sync.sh`, `tools/ds4-export.sh`, and `tools/ds4-check.sh`

### ds4-py

- Expected local path: `/Volumes/WD_Black_SN8100/work/ds4-py`
- Upstream pin: `src/ds4py/abi/pins.py`
- Native ABI: `src/ds4py/_native/`
- Decode: `src/ds4py/engine/decode.py`
- Prompt and chat: `src/ds4py/engine/prompt.py`
- CLI and runtime: `src/ds4py/agent_cli.py` and `src/ds4py/agent_composition.py`
- Pax: `src/ds4py/pax_launcher.py` and `src/ds4py/pax_plugin.py`

### Reviewed Upstream

Fetch `https://github.com/antirez/ds4.git` before implementation. Use this commit as the pristine checkout:

```text
f9d70f7b2b962523c4d93624d1ff1651153031df
```

On 2026-12-18, `git ls-remote` showed this commit on the remote `main` branch. Do not move the target to a newer `main` without approval. If you need another commit, record the differences and reason, then ask the owner.

Do not cite a patched Satyrn `.ds4/tree` or `.ds4/check/qwen35` as evidence about upstream. Use a pristine source tree or `git show <reviewed-upstream-commit>:<path>` to inspect upstream APIs.

---

## Required Setup

- [ ] Read `AGENTS.md`, the README, and the development guide in each repository.
- [ ] Create a dedicated branch and git worktree for each repository. Do not change an existing dirty checkout, `.ds4/tree`, model, or build output.
- [ ] Use the existing devenv and uv workflow. Do not create another Python environment.
- [ ] In ds4-py, read `docs/specs/2026-10-21-ds4-py-design.md` sections 10 and 12. Read `docs/plans/2026-11-03-tentative-decode-transactions.md`.
- [ ] In satyrn-agent, read `docs/specs/2026-10-24-ds4-patch-series-design.md`, including the section 6 workflow. Read the Qwen4 and Bonsai specifications.
- [ ] Record the current baseline.
- [ ] Before implementation, write specifications and plans in each repository under `docs/specs/` and `docs/plans/`. Include the pull request split and ABI compatibility policy. Resolve findings from a fresh-context reviewer.
- [ ] Do not write runtime code before you decide how to support both the old `FORK` pin and the new upstream ABI. If you will break the old ABI or remove `FORK` support, ask the owner first.

---

## Design Decisions

### 1. Do Not Equate Upstream Adoption With Deleting Every Patch

Do not delete Qwen4 patches `0019` through `0055` as one block. Classify each patch:

- `subsumed`: Upstream provides the same feature, so remove the patch.
- `carry`: Upstream lacks a required fix or optimization, so retain a small patch.
- `defer`: Measure correctness and performance after migration, then propose the change upstream.
- `unrelated`: The patch supports dense qwen35, DFlash, or Bonsai, so retain it.

Inspect each M4 Max default gate, Q6_K/Q4_K/BF16 kernel, GDN geometry rule, compact thinking rule, tool role, legacy escaping rule, PLE validation rule, and duplicate fused-entry rejection rule against upstream.

Preserve existing branches, refs, and the patch ledger. Use `ds4-export --force` only after you preserve the existing scratch tree and unexported work. Do not edit exported patches by hand.

### 2. Record the Qwen4 Model Artifact Migration

One upstream-tested artifact is:

```text
Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf
```

The old Satyrn target `Qwen4-35B-A3B-Q4_K_M.gguf` stores Q5_0 n-grams. The upstream artifact stores the BF16 n-gram table. Their tensor layouts also differ. Do not promise support for the old artifact after migration without evidence. Record the choice to retain the old artifact or adopt the upstream artifact in the specification and migration notes.

### 3. Use Automatic Exact Sampling for Qwen4 MTP

At the reviewed upstream commit, native code sets `dspark_exact_sampling = true` when Qwen4-35B enables `glm_mtp`. See the `DS4_VARIANT_QWEN4_35B && e->glm_mtp` branch in `ds4.c`. Do not add a custom `--mtp-exact-sampling` flag for Qwen4 parity.

Keep generic Qwen3.8, GLM, and DSpark exact-sampling interfaces outside this scope. Make sure that the Qwen4 automatic native behavior remains active.

### 4. `glm_mtp = true` Is Only One Part of MTP

Setting `EngineOptions.glm_mtp` does not provide useful speculative decoding when ds4-py continues to use the `PlainStep` `sample → eval` loop. Add a production `SpeculativeStep` that calls upstream `ds4_session_eval_speculative`.

Use `ds4_engine_mtp_draft_tokens > 1` as the capability gate. Keep `PlainStep` when MTP is off or unsupported. Do not call `eval_speculative` for Qwen4 with MTP off, because native code can enter its greedy argmax path.

### 5. Separate the Upstream ABI Migration From Runtime Features

Adding `ngrams_in_ram` to `ds4_engine_options` changes the structure layout. Rebuilding an old library does not make that layout compatible. Decide first how to support the new upstream and old `FORK`, or how to migrate `FORK` support.

Treat these items as one ABI change:

- The exact position of `ds4_engine_options.ngrams_in_ram`
- `ds4_sampling_options`
- `ds4_engine_is_qwen4_35b`
- `ds4_apply_qwen4_sampling_defaults`
- `ds4_session_begin_sampling`
- `ds4_session_note_output`
- `ds4_session_eval_speculative`
- `ds4_engine_mtp_exact_sampling` as a required core binding, plus a read-only `EngineInfo` or session accessor for PR 3 restart decisions and live tests

Update the ctypes signatures, compile probes, layouts, manifest, fixtures, known headers, and build and check tests. State the required or optional policy for symbols that the fork lacks. Test that an old manifest cannot load silently.

---

# PR 1: ds4-py Upstream Pin and ABI Migration

## Goal

Build and check the new upstream source safely. Do not include MTP or sampling runtime behavior in this pull request.

## Target Files

- `src/ds4py/abi/pins.py`
- `src/ds4py/_native/bindings.py`
- `src/ds4py/_native/structs.py`
- `src/ds4py/_native/typemap.py` when new structure support requires it
- `tests/fixtures/ds4-headers/`
- `tests/abi/` and `tests/native/`
- `docs/patches/ds4-metal-language-version-*.patch`
- `docs/development.md`

## Tasks

- [ ] Record the upstream commit and the source, header, and library hashes.
- [ ] Update `KNOWN_HEADERS` and the header fixtures. Do not treat an unknown-header warning as a pass without review.
- [ ] Add `EngineOptions.ngrams_in_ram` in the upstream field order. Do not add a public n-gram preload switch in this change. Keep the default false.
- [ ] Add the `SamplingOptions` ctypes structure to the layout probes.
- [ ] Add the Qwen4 identity, sampling, presence, and speculative bindings.
- [ ] If you promote `ds4_engine_sampling_defaults` to core, resolve duplicate extension bindings in satyrn-agent and `tests/fixtures/ext_site`. The reviewed pristine upstream lacks this symbol, so use `required=False`. Do not stop the upstream build with a required probe failure. Optional bindings still need a manifest probe record, so rebuild old fork manifests. Add a regression test for core redeclaration errors from `discover_extension_bindings()`.
- [ ] If upstream contains the Metal language-version patch, mark the local patch retired. Do not retain a manually rebased patch against old source context.
- [ ] Test the behavior for old forks and old manifests. If loading must fail, return a clear `AbiMismatch` and migration instructions.
- [ ] Run `ds4py build` and `ds4py check` with the upstream source. If you retain fork compatibility, run the same tests with that source tree.

## Completion Criteria

- The ABI and build tests pass.
- The new upstream library passes the required binding and layout checks.
- The loader rejects an incompatible old ABI.
- Existing portable tests show that default runtime sampling and decoding did not change.

---

# PR 2: ds4-py Qwen4 Thinking, Sampling, and Native Chat Parity

## Goal

Match upstream native behavior for Qwen4-35B named thinking modes, mode-dependent sampling, presence penalties, compact thinking, and tool-role rendering.

## Required Behavior

### Thinking

- Pass `--nothink`, low, medium, high, and max to native code.
- Use the upstream Qwen4-35B mapping: `off / low / high / high / xhigh`.
- Restrict numeric `--think-level N` to DeepSeek V4.1. Reject it clearly for Qwen4 instead of silently mapping it to high.
- Preserve existing Qwen3.8 and Hermes rendering.

### Sampling

Use `ds4_apply_qwen4_sampling_defaults` at the reviewed upstream commit as the source of truth.

| Mode | temperature | top-p | top-k | min-p | presence penalty |
| --- | ---: | ---: | ---: | ---: | ---: |
| thinking | 1.0 | 0.95 | 20 | 0 | 0 |
| non-thinking | 0.7 | 0.8 | 20 | 0 | 1.5 |

- Resolve defaults that need a native engine handle on the engine owner worker.
- Do not overwrite explicit `--temp`, `--top-p`, `--top-k`, or `--min-p` values with native defaults.
- Distinguish an explicit `--top-k 0` from an unset value.
- Add `--presence-penalty` to the relevant stock, raw, and Pax configuration paths. Use the native default only when the user did not set a value.
- Store the presence penalty in `SamplingPolicy`.
- Use the same resolved policy in raw, agent, and Pax. Record the intentional Qwen4 raw default change.
- When `Session.set_think` changes the mode, resolve the mode-dependent defaults again, as upstream `/think` does. Preserve explicit user overrides. Apply new defaults only to unset fields.

### Presence Penalty State

- On both chat and raw paths, call `ds4_session_begin_sampling(session, presence_penalty)` once when a new generation round starts. Skip the call when the job resumes and `GenerateJob.resume` is true. Add a dedicated test that proves that raw `--presence-penalty` takes effect.
- Do not reset the bias when the same response resumes after reserve compaction or when a paused round resumes.
- Do not call `begin_sampling` for reserve compaction or summary jobs, or for internal summary decoding. A summary on the same session must not overwrite or clear the paused response penalty and bias.
- Call `ds4_session_note_output` exactly once for each non-stop token that native evaluated and the response retains.
- Do not count rejected drafts, stop tokens, rewound tokens, or internal summary tokens.
- Keep native per-row handling for pending tokens during speculative verification. Do not add a second presence bias in Python.
- Use tests to define reset and continuation behavior for rewind, restore, fork, resume, summary, and compaction.

### Native Chat and Tool Templates

The current `PromptBuilder` constructs Qwen tool results manually as `user + <tool_response>`. For Qwen4-35B, use the upstream native `tool` role and compact thinking.

- Identify Qwen4-35B with `ds4_engine_is_qwen4_35b`.
- Use native `ds4_chat_append_message` or the existing engine render API. Tokenize tool payloads as plain text.
- Upstream C appends one `tool` message for the observation from the full assistant tool-call block. That message contains every call result. Keep the current grouped ds4-py `results` list as one Qwen4-35B `tool` message. Do not split adjacent results into separate messages. Match the upstream `Tool result N (name):` headers, payload text, and single-newline boundaries in fixtures. Fix the payload newline difference from `"\n\n".join(results)`. Keep Qwen3.8 token IDs unchanged.
- Add fixtures for `</think><|im_end|>`, literal role markers, newlines, and multiple tool results.
- Preserve token IDs for existing Qwen3.8 `user + <tool_response>`, Hermes, GLM, and DSML paths.

## Main Tests

- [ ] `test_qwen4_sampling_defaults_and_explicit_overrides`
- [ ] `test_qwen4_numeric_think_level_is_rejected`
- [ ] `test_qwen4_35b_tool_result_uses_native_tool_role`
- [ ] `test_qwen38_tool_rendering_is_unchanged`
- [ ] `test_presence_penalty_counts_only_committed_tokens`
- [ ] `test_presence_penalty_survives_reserve_resume_without_reset`
- [ ] Pax settings serialization and launcher forwarding tests

---

# PR 3: ds4-py and Pax Embedded MTP With SpeculativeStep

## Goal

Enable the MTP layer in the Qwen4 main GGUF through stock, raw, and Pax. Run real speculative decoding while preserving the ds4-py parser, transcript, and KV provenance.

## Configuration Plumbing

Pass the setting through every relevant layer:

- `ds4py.open(..., mtp: bool = False)`
- `EngineConfig`
- `engine_options(...).glm_mtp`
- `EngineOpenOptions`
- `DefaultAgentExtension.open_session`
- Raw CLI
- Stock agent CLI
- `DS4Settings`
- Pax launcher and plugin

Keep the default off. Do not change the meaning of the existing external `mtp_path` and `mtp_draft_tokens` settings.

Note: satyrn-agent already defines `--mtp {auto,on,off}`. A boolean ds4-py `--mtp` flag will conflict in argparse. Choose one policy in the specification before implementation:

1. Let ds4-py own tri-state `--mtp [auto|on|off]`. Remove the duplicate Satyrn definition in the later adoption pull request.
2. Use a distinct generic option name and preserve the existing Satyrn `--mtp` option.

For either policy, test the default-off state, Pax forwarding, diagnostics for unsupported models, and the Satyrn extension parser. Do not register the same option twice.

## Native Wrapper

Add a wrapper with this contract to `SessionHandle`, `NativeSession`, and FakeNative.

Use the exact native prototype:

```c
int ds4_session_eval_speculative(
    ds4_session *s, int first_token, int max_tokens, int eos_token,
    float temperature, int top_k, float top_p, float min_p, uint64_t *rng,
    int *accepted, int accepted_cap, char *err, size_t errlen);
```

- The four scalar sampling arguments are `temperature`, `top_k`, `top_p`, and `min_p`. Do not pass `ds4_sampling_options` or a presence penalty. Native code applies the presence penalty from the session state set by `begin_sampling`.
- The `max_tokens` budget includes the first token. Pass the same remaining budget as the C agent's `max_tokens - generated`. Use `accepted_cap=17`.
- Return the native committed token IDs from the `accepted` output parameter. The first ID is the first token.
- The Qwen4 branch ignores `eos_token` and ignores `max_tokens` beyond the capacity limit. It can return one to three tokens, including greedy depth 3. Python owns stop detection, token limits, and rewinds.
- On a negative status, preserve the native error in `EngineError`.
- On a zero return without cancellation, treat the result as the equivalent of `decode returned no tokens`.
- Do not call the wrapper when the first token is a stop token.

Do not use `EngineInfo.mtp_draft_tokens` alone as proof that MTP ran.

## Production SpeculativeStep

Reuse the existing `DecodeContext.begin_staging()`, `stage()`, `publish()`, and `discard()` methods. Do not add a parallel parser or history mechanism.

- Set `hooks_every_sample = False`.
- When logits hooks exist, use `PlainStep` under the existing `generate()` rule.
- Select this step only when `mtp_draft_tokens > 1`.
- Add a public read-only accessor for the remaining token budget to `DecodeContext`. Do not read `_accepted` or `_limit` from outside the context.
- Test cancellation before each block.
- If a native block reaches a stop, tool completion, parser error, stop sequence, token limit, or context reserve, publish only the retained prefix.
- Rewind native state to `block_start + kept` when native evaluated an extra suffix.
- Call `note_output` only for retained tokens.
- When tool syntax changes the greedy requirement during exact sampling, use the upstream C agent replacement, re-evaluation, and restart rule. Apply it only when `ds4_engine_mtp_exact_sampling(...) && temperature > 0` and a later token remains in the block with `ti + 1 < ntok`. Do not rewind and re-evaluate the final block token unnecessarily.
- Do not fall back to `PlainStep` after a block starts.
- Do not publish uncertain tokens after a native, rewind, or hook failure.
- Compare native position, transcript, sampled-token history, parser state, event order, and RNG state with the serial reference.

## Main Tests

- [ ] With the default off, assert `glm_mtp == false` and no SpeculativeStep.
- [ ] With MTP on and a supported model, assert `glm_mtp == true`.
- [ ] With Qwen4 MTP off, assert that the code does not call `eval_speculative`.
- [ ] `test_speculative_step_honors_remaining_budget`
- [ ] `test_speculative_step_matches_plain_at_stop_and_tool_boundaries`
- [ ] Three-token blocks, the 17-token capacity, empty blocks, and native errors
- [ ] Stop-before, token limits, tool completion, malformed parser input, and stop sequences
- [ ] Cancellation, context reserve, resume, save and restore, and payload behavior after rewinds
- [ ] Presence penalties for retained and discarded speculative tokens
- [ ] Greedy changes at a Qwen opener and exact-sampling restarts
- [ ] PlainStep selection when logits hooks exist
- [ ] Option forwarding for stock, raw, Pax, and the Satyrn extension

---

# PR 4: satyrn-agent Native Pin and Patch Series Migration

## Goal

Move the Satyrn core Qwen4 implementation to upstream. Rebuild only the required custom patches on the new pin.

Do not combine this work with a ds4-py runtime pull request. The new patched tree needs the PR 1 ABI support for build and check commands. Record this dependency in the pull request descriptions.

## Tasks

- [ ] Save the current `upstream.pin`, all patch tree IDs, and `ds4-check` results.
- [ ] Audit upstream adoption for `0019` through `0055`, `common/0001` through `0003`, and `qwen35/0001` through `0018`.
- [ ] Create `docs/reports/2026-12-18-qwen4-upstream-patch-retirement.md`. Include a table of patch numbers, features, upstream evidence, dispositions, replacement pull requests, and test results.
- [ ] Do not decide whether to retain M4 Max optimizations from source similarity alone. Measure them again against upstream before you decide.
- [ ] Update `upstream.pin` to the reviewed upstream commit.
- [ ] Recreate a clean scratch tree. Rebase and re-export retained patches through the `ds4-sync` and `ds4-export` workflow.
- [ ] Preserve Bonsai patches `0056` through `0102` and dense qwen35/DFlash. Resolve overlapping changes to `ds4.c`, `ds4.h`, CUDA, and variant identities individually.
- [ ] If the common patch set becomes empty, update the tooling behavior that makes `ds4_patch_files` reject an empty directory.
- [ ] Record the migration from the old Qwen4 GGUF to the upstream GGUF in the README and specifications.
- [ ] Resolve the collision between upstream and old Satyrn variant IDs. Use these facts: upstream has `QWEN4_35B=7`. The current patched tree has `QWEN35=7`, `QWEN4_35B=8`, and `BONSAI25=9`. Satyrn maps `7 -> QWEN35` and `8 -> BONSAI25`. Rederive `ModelFamily.from_variant` from the rebased header. Represent Qwen4-35B explicitly or reject it. Update `test_config_io.py`. Do not retain the old numeric mapping.
- [ ] Do not route Qwen4 into the existing Bonsai `MTPStep` or DFlash automatic selection. Satyrn currently registers a think-budget logits hook on every round. When a hook exists, ds4-py replaces a `SpeculativeStep` with `hooks_every_sample=False` by `PlainStep`. Until you adapt or disable the hook for Qwen4 MTP and add a test that proves SpeculativeStep selection, reject Qwen4 MTP explicitly in Satyrn. Do not report MTP as active from `--mtp` or `EngineInfo` alone.

## Completion Criteria

- The patch ledger matches the files.
- `ds4-check` reconstructs every prefix from the pristine pin.
- Non-Qwen4 model targets reconstruct successfully.
- Qwen4 remains available through upstream instead of being removed.
- Every custom optimization not ported has a `defer` record.

---

# PR 5: satyrn-agent ds4-py Adoption

Start this work after the ds4-py pull requests merge. Do not point a permanent dependency at an unmerged ds4-py feature branch.

- [ ] Update the ds4-py commit in `pyproject.toml` and `uv.lock`.
- [ ] Resolve `--mtp` ownership between ds4-py and Satyrn.
- [ ] Make sure that the Satyrn sampling merge preserves Qwen4 native defaults and the presence penalty.
- [ ] Separate Qwen4 and Bonsai MTP and DFlash policies by model family.
- [ ] Update model-free scenarios, coverage, and native patched-engine end-to-end tests.
- [ ] Keep the 100% coverage gate for new features.

---

## Required Tests

### ds4-py Portable and Static Tests

```bash
uv run --frozen --extra agent prek run --all-files --show-diff-on-failure
mkdir -p /tmp/ds4-quality-empty-home
HOME=/tmp/ds4-quality-empty-home uv run --frozen --extra agent pytest -m "not build and not live" -q
uv build --wheel
unzip -l dist/*.whl | grep -q 'ds4py/abi/Makefile.lib'
```

Run focused tests for at least `tests/abi`, `tests/native`, `tests/engine/test_tentative_decode.py`, `tests/engine/test_multi_token_step.py`, prompt rendering, sampling, agent composition, and the Pax launcher and plugin.

### satyrn-agent Portable and Static Tests

```bash
uv run --frozen prek run --all-files --show-diff-on-failure
bash tests/ds4_tools_test.sh
uv run --frozen pytest tests/e2e/model_free \
  --cov=satyrn_agent --cov-branch --cov-report=term-missing \
  --cov-fail-under=100
ds4-check --model qwen35
```

When a stage needs native builds, select an external ds4-py checkout and run `ds4-check --model qwen35 --build`. Use `tools/ds4-cuda.sh` for CUDA changes.

### Qwen4 Live Acceptance

- Stop other ds4 and Pax processes. Reserve Metal memory and the process lock.
- Record the pristine upstream source, official Qwen4 GGUF, model, source, and library SHA-256 values, hardware, backend, context, seed, and every command.
- Use `--ctx 16384` or larger. A Pax initial prompt can exceed 8192 tokens before the user request.
- Run Qwen4 in both thinking and non-thinking modes.
- For the ordinary and MTP greedy comparison, use `--nothink --temp 0 --seed 1 --presence-penalty 0`.
- Use test-only observation to show that `eval_speculative` returned at least two tokens at least once. Do not infer MTP activity from `EngineInfo` or generation speed.
- At nonzero temperature, make sure that Qwen4 native exact sampling is active. Do not require byte-identical output, because RNG consumption differs.
- Test stop tokens, tool calls, tool results, fresh-process resume, KV payloads, cancellation, and continuation after compaction.
- Test a real read and write tool round and `/resume` in Pax.
- If greedy tokens differ, investigate the upstream batched verifier floating-point reduction behavior. Do not hide the result or report an exact match.
- If you cannot run the Qwen3.8 live regression, record `not run` and the reason. Do not call portable tests native parity.

---

## Out of Scope

- Rewriting the core Qwen4 native implementation in another fork
- Removing Qwen3.8 support
- Rewriting dense qwen35 DFlash
- Reusing Bonsai custom MTP for upstream Qwen4
- New vision, ROCm, tensor parallelism, or SSD streaming support
- Porting M4 Max optimizations in bulk without new measurements
- Deleting old native branches or refs
- Treating model quality benchmarks as native acceptance
- Changing the stock TUI or Pax default frontend

---

## Delivery and Reporting

For each pull request, record the RED to GREEN test cycle, focused tests, complete static gate, portable suite, and required native evidence. Use logical commits. Run each repository's review loop, push the branch, and open the pull request.

Include these items in the final report:

1. The adopted upstream commit and both repository pull request URLs
2. The treatment of `FORK` and the old ABI
3. The list of `subsumed`, `carry`, and `defer` Qwen4 patches
4. The Qwen4 model artifact migration
5. The MTP option and Satyrn compatibility policy
6. Thinking, sampling, and tool template changes
7. Evidence that live MTP returned multiple tokens
8. Test results or explicit not-run items for Qwen3.8, dense qwen35, DFlash, and Bonsai
9. Remaining limits and follow-up pull requests

Report portable tests, real generation, MTP activity, performance improvements, and model quality as separate evidence. Do not mark an untested item complete.
