# Satyrn Qwen4 Upstream Migration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace duplicate Satyrn Qwen4 native support with reviewed upstream and adopt the merged ds4-py Qwen4 runtime in two stacked pull requests.

**Architecture:** Preserve the old patch history, rebase only audited topical commits onto pristine upstream, and regenerate owned patch ranges with the canonical tools. A separate adoption layer updates the merged ds4-py dependency and keeps Qwen4, dense DFlash, and Bonsai MTP policies distinct.

**Tech Stack:** Bash patch tools, Git format-patch/rebase, Python 3.14, pytest, devenv, uv, gh stack.

**Spec:** [Satyrn Qwen4 upstream migration design](../specs/2026-12-18-qwen4-upstream-migration-design.md)

## Global Constraints

- The new pin is exactly `f9d70f7b2b962523c4d93624d1ff1651153031df`.
- Preserve old branches, refs, patch tree IDs, and scratch work; never hand-edit exported patches or use `ds4-export --force` before preserving them.
- Do not port M4 Max optimizations without new measurements; record every omission as `defer`.
- Support `Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf`; do not promise old Q5_0-artifact compatibility.
- Rebased identities are Qwen4-35B=7, dense qwen35=8, Bonsai25=9; unknown variants fail.
- Reject Qwen4 embedded MTP while Satyrn's always-on think hook forces `PlainStep`.
- PR 5 cannot change the permanent ds4-py pin until ds4-py PRs 1–3 merge.
- Run all project commands through `devenv shell --`; write focused failing tests before runtime changes.
- Portable tests and builds are not live generation, MTP activity, performance, or model-quality evidence.

## Review Focus

- Every old patch, including shared/common and overlapping Bonsai topics, needs an evidence-backed disposition; Task 1 requires the complete ledger and pristine reconstruction.
- Variant renumbering must not silently turn Qwen4 or Bonsai into dense qwen35; Task 1 pins exact family selection and unknown-value rejection.
- Qwen4 native sampling must not be overwritten by legacy Satyrn defaults; Tasks 1 and 2 pin merge behavior before and after dependency adoption.
- Qwen4 MTP configuration must not produce a false active claim while the think hook forces `PlainStep`; Tasks 1 and 2 pin explicit rejection and family-specific policies.
- Empty patch directories and stale scratch refs must not destroy or bypass work; Task 1 exercises tooling behavior only if the audited common range becomes empty.

---

### Task 1: Native pin and patch-series migration

**Files:**
- Modify: `upstream.pin`, `patches/common/`, `patches/qwen35/`
- Modify: `tools/ds4-lib.sh` and `tests/ds4_tools_test.sh` only if common becomes empty
- Modify: `src/satyrn_agent/config.py`, `src/satyrn_agent/controller.py`, `src/satyrn_agent/engine.py`, `src/satyrn_agent/mtp.py` as required for identity/rejection
- Modify: `README.md`, `docs/development.md`, relevant Qwen4/patch-series specs, `tests/e2e/model_free/test_config_io.py`, `tests/e2e/model_free/_native.py`, scenarios
- Modify: `tests/e2e/schema/scenario.schema.json` and regenerate `tests/e2e/scenarios/_generated/scenario_types.py` plus the production DTO job if its schema references change
- Create: `docs/reports/2026-12-18-qwen4-upstream-patch-retirement.md`, the spec and this plan

**Interfaces:**
- Consumes: ds4-py PR 1 as an external build/check checkout; no permanent dependency change.
- Produces: reconstructed native Qwen4/dense/Bonsai tree, explicit `ModelFamily.QWEN4_35B`, artifact migration notes, and a complete patch disposition report for Task 2.

- [ ] **Step 1: Record the immutable old baseline**

Before any `ds4-sync` or pin change, archive an existing `.ds4/tree` with a Git bundle/clone in the migration workspace and save old `upstream.pin`, every patch digest, all common/model boundary refs, Git tree IDs, and final tree ID. Preserve dirty/unexported work and create durable old refs instead of relying on `.ds4/tree` surviving. Only after the archive is complete, materialize old history in a separate scratch path and run `ds4-check --common-only` plus `ds4-check --model qwen35` at the old pin.

Expected: old series reconstructs successfully and baseline identities are recorded; a dirty/unexported tree stops the migration for preservation rather than being deleted.

- [ ] **Step 2: Audit every patch against pristine upstream**

Compare common 0001–0003 and qwen35 0001–0055 with the pristine reviewed source. Record old ID, `subsumed`, `carry`, `defer`, or `unrelated`, exact upstream function/test evidence, replacement PR, new ID/removal, and planned test for every row. Audit later 0056–0102 for overlaps and mark them unrelated unless a specific resolution is needed. Classify Q5_0 old-artifact support and all unmeasured M4 Max optimizations as `defer`; do not infer performance from similarity. Narrow any retained qwen35 0004 dense/Bonsai sampling branch so it cannot override upstream Qwen4 defaults.

Run a script that compares report old identifiers with the preserved old patch ledger.
Expected: every old patch appears exactly once and every disposition has evidence; post-export checks use old→new mappings rather than expecting old filenames to survive renumbering.

- [ ] **Step 3: Write failing variant and Qwen4-MTP policy tests**

Update the model-free native harness and scenario schema/types so Qwen4=7, qwen35=8, Bonsai=9 and a raw unknown variant are representable. Add `test_config_io.py` and scenarios for those mappings, unknown rejection, and explicit Qwen4 embedded-MTP/DFlash rejection while the think hook is installed. Add controls proving dense DFlash and Bonsai `MTPStep` policies are unchanged. Pin Qwen4 XHIGH→MAX and MEDIUM→MEDIUM while Bonsai XHIGH→HIGH remains unchanged.

Run: `uv run --frozen pytest tests/e2e/model_free/test_config_io.py tests/e2e/model_free/test_mtp.py tests/e2e/model_free/test_scenarios.py tests/e2e/model_free/test_schema.py -q`
Expected: FAIL because Qwen4 identity and the explicit rejection do not exist.

- [ ] **Step 4: Implement the smallest Python identity and rejection change**

Add the explicit family and rebased mapping. Pass the actual family through `RuntimeController` into MTP policy and add a Qwen4 branch that rejects explicit MTP/DFlash without automatic selection, active status, or counters. Keep existing dense DFlash/Bonsai behavior and do not enable Qwen4 `SpeculativeStep` while a logits hook exists. Apply the family-specific reasoning-effort mapping.

Run Step 3 tests. Expected: PASS.

- [ ] **Step 5: Rebuild native history at the new pin**

Update `upstream.pin`, create a clean scratch tree at the reviewed commit, and rebase/export common and qwen35 ranges separately. Remove only patches whose report rows are `subsumed` or `defer`; carry the smallest required correctness/compatibility fixes and all unrelated dense/DFlash/Bonsai work. Resolve `ds4.c`, `ds4.h`, Metal, CUDA, and variant conflicts individually. Preserve Bonsai=9 while moving dense qwen35 to 8 around upstream Qwen4=7. Add a native test assertion for all three numeric constants and keep the Python mapping synchronized. Narrow retained dense/Bonsai sampling defaults away from Qwen4.

Expected: scratch history is linear, all required trailers remain, and no generated patch is hand-edited.

- [ ] **Step 6: Handle empty common only if required**

If the audit exports no common commits, first add a failing shell regression proving only an empty owned common directory is valid, zero-path `git am` is skipped, and missing/non-directory or empty model paths still fail. Implement the smallest sync/check/export correction and rerun that test. The preliminary upstream audit indicates common host/Metal fixes remain, so if common remains nonempty record this branch as not applicable.

Expected: the focused shell test is RED before and GREEN after any tooling behavior change.

- [ ] **Step 7: Document artifact and patch migration**

Update README and relevant specs with the BF16-n-gram artifact, old-artifact limitation, new variant identities, and Qwen4-MTP restriction. Complete the report with actual rebase/export results and every deferred measurement.

Run: `git diff --check`, the preserved-old-ledger completeness check, and post-export old→new/new→old mapping validation.
Expected: PASS; every old ID maps once, every new file is accounted for, and no undocumented old-artifact promise remains. Record artifact source revision/SHA-256 when available and separate reconstruction, build, generation, MTP, performance, and quality evidence.

- [ ] **Step 8: Verify reconstruction, builds, and portable suites**

Run:

```bash
uv run --frozen prek run --all-files --show-diff-on-failure
bash tests/ds4_tools_test.sh
uv run --frozen pytest tests/e2e/model_free --cov=satyrn_agent --cov-branch --cov-report=term-missing --cov-fail-under=100
ds4-check --common-only
ds4-check --model qwen35
```

Then use the external ds4-py PR 1 checkout for `ds4-check --model qwen35 --build` and record its commit/library identity. PR 4's permanent old Python pin cannot load the new ABI, so any PR 4 live gate must use that compatible external environment; otherwise mark it `not run`. Run available native Qwen3.8/dense/DFlash/Bonsai/Qwen4 gates separately; mark missing hardware/models `not run`.

Expected: all executed checks pass; every prefix reconstructs; Qwen4 comes from upstream; nonported optimizations have `defer` records. Commit logical docs, Python, and generated patch commits on `qwen4-upstream/04-native-patches`.

### Task 2: Merged ds4-py adoption

**Files:**
- Modify: `pyproject.toml`, `uv.lock`
- Modify: `src/satyrn_agent/settings.py`, `src/satyrn_agent/cli.py`, `src/satyrn_agent/engine.py`, `src/satyrn_agent/controller.py`, `src/satyrn_agent/capabilities/sampling.py`, model policy modules as required
- Modify: `tests/e2e/model_free/`, `tests/e2e/scenarios/`, schemas/generated DTOs if public config changes, `tests/e2e/README.md`, native E2E tests
- Modify: README and migration report evidence

**Interfaces:**
- Consumes: merged ds4-py PRs 1–3 and Task 1 native tree/family policy.
- Produces: permanent merged ds4-py commit, nonconflicting `--embedded-mtp`, preserved native sampling/presence, and family-specific DFlash/Bonsai/Qwen4 behavior.

- [ ] **Step 1: Check the merge gate**

Resolve the merged ds4-py commit containing PRs 1–3 and verify its SHA in the upstream ds4-py repository. If any required PR is unmerged, stop this task before editing dependency files and leave this branch as a local stack placeholder.

Expected: one merged commit contains all three reviewed ds4-py layers.

- [ ] **Step 2: Write failing adoption and CLI ownership tests**

Pin the new ds4-py commit, `--embedded-mtp` carriage through `SatyrnAgentExtension.open_session` and `satyrn_agent.open`, and Satyrn `--mtp auto|on|off` registration in one parser without duplicate-option errors. Add explicit Qwen4 rejection for `--embedded-mtp`, `--mtp on`, and `/mtp on`; add Qwen4 auto/off, non-Qwen4 forwarding, Bonsai tri-state, dense DFlash, default-off, and no-false-active-status controls.

Run focused `test_harness_cli.py`, `test_mtp.py`, and dependency-contract tests.
Expected: FAIL against the old dependency and missing option ownership.

- [ ] **Step 3: Update the locked dependency and option forwarding**

Point `pyproject.toml` and `uv.lock` only at the merged commit, synchronize with uv, and carry ds4-py's distinct boolean through the CLI/open seams. Reject rather than forward explicit Qwen4 embedded MTP; preserve valid non-Qwen4/default-off forwarding. Do not rename Satyrn's Bonsai `--mtp` or external `mtp_path`/draft settings.

Run Step 2 tests. Expected: PASS.

- [ ] **Step 4: Write failing sampling/presence adoption scenarios**

Prove Qwen4 thinking/non-thinking native defaults, every explicit override including zero, presence penalty, and `set_think` re-resolution use ds4-py's policy plus explicit Satyrn overrides. Separately prove dense qwen35 and Bonsai retain their native extension defaults plus explicit overrides. Resolve family before choosing that ownership. Prove no Qwen4 MTP active claim from options or info alone.

Run focused engine/generation/scenario tests.
Expected: FAIL where legacy sampling merge or family policy discards the new policy.

- [ ] **Step 5: Implement minimal sampling and family-policy corrections**

Resolve model family before sampling. For Qwen4, use ds4-py's resolved policy plus explicit Satyrn overrides; for dense/Bonsai, retain native extension defaults plus explicit overrides. Keep Qwen4/Bonsai/DFlash decode policies separate. Update model-free scenarios and native patched-engine coverage without weakening existing expectations.

Run Step 4 tests. Expected: PASS.

- [ ] **Step 6: Regenerate contracts if changed and run all gates**

If public JSON/TOML configuration changed, update schemas and run `datamodel-codegen --all-jobs`; otherwise record no schema change. Run the complete static gate, 52-test shell suite, model-free 100% coverage suite, `ds4-check --model qwen35`, and available real patched-engine E2E. Record Qwen3.8, dense qwen35, DFlash, Bonsai, and Qwen4 live evidence or explicit not-run reasons.

Expected: all executed checks pass and coverage remains 100%. Commit `feat: adopt merged Qwen4 ds4-py runtime` on `qwen4-upstream/05-ds4py-adoption`.

- [ ] **Step 7: Review and submit the stack**

Run `/review-loop` on each stacked diff, fix P0 and actionable P1 findings through RED→GREEN, and record remaining minors. Submit only complete layers with `gh stack submit --open`; link PR 4 to ds4-py PR 1 and PR 5 to all merged companion PRs. Do not merge the stack as part of implementation.
