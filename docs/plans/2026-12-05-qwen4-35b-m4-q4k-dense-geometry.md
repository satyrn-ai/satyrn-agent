# Qwen4 Q4_K Dense GEMV Geometry Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Establish a robust decode win over pinned llama.cpp by tuning only the Qwen4 Q4_K dense GEMV geometry without changing arithmetic or other models.

**Architecture:** Factor the existing classic Q4_K host dispatch into an NSG-parameterized helper while keeping the generic caller at NSG=2. A Qwen4-specific wrapper selects NSG=2/4/8 for up to three decode rows and falls back to the existing generic path. Promotion requires bitwise numerical equality and paired production wins at both contexts.

**Tech Stack:** C99, Objective-C Metal host dispatch, Metal shaders, Python 3 benchmark/evidence scripts, devenv + uv.

**Spec:** `docs/specs/2026-12-05-qwen4-35b-m4-q4k-dense-geometry-design.md`

## Global Constraints

- Work only in `.worktrees/qwen4-35b-ds4` on `feat/qwen4-35b-ds4`; ds4 remains pinned except for exported scratch commits.
- `E=/Users/koudai/work/satyrn-handoff/evidence/qwen4-35b`; the logits source is `$E/ds4_prompt_logits.c` and the fixed IDs are `$E/parity/chat-logits/teacher-forced-ids.txt`.
- Keep the stock GGUF unchanged. Do not modify the main checkout or `/Users/koudai/work/llama.cpp-qwen4`.
- Before every build or model run, require an empty `lsof | grep -E '\.gguf|libds4'`; run one model process at a time and use `timeout -k 10` for model execution.
- Use the canonical `devenv` + `uv` workflow and TDD. A label for an ignored environment variable is not a variant test.
- New defaults are M4-Max-only and retain explicit rollback. Other models and generic NSG=2 dispatch remain unchanged.
- Require all 248,320 fixed autoregressive logits byte-identical, identical token IDs, argmax 4105, KL 0, and maximum difference 0.
- Promotion requires at least 1% median improvement and 6/7 pair wins at both 2048 and 8192 in seven fresh-process ABBA pairs.
- Preserve the original exact chat traces under the approved backend-aware correctness policy; do not claim external MTP or production readiness.
- Keep repository documents, evidence summaries, commits, and PR text in English. Push/update draft PR #50 only; never merge or mark ready.

## Review Focus

- An ignored NSG override can produce a false GREEN: Task 1 adds a canonical geometry accessor assertion before dispatch.
- Factoring shared host code can silently change generic callers: Task 1 compares generic output and geometry before and after the refactor.
- Ragged output rows can overwrite sentinels when NSG changes: Task 1 tests non-multiple output widths for every NSG and T=1/2/3.
- Non-Apple builds can acquire unresolved Metal symbols: Task 1 compiles/runs the zero fallback and Task 3 repeats the reconstructed gate.
- A median from a different session can be presented as a win: Task 2 uses only same-run ABBA pairs, and Task 3 uses fresh interleaved llama.cpp pairs.

**Status:** Completed as a rejected performance experiment. The numerical suite passed, but repeated profiles kept generic NSG=2. The implementation commits were discarded before push; no patch 0054 remains in the delivered series.

---

### Task 1: Qwen4-specific NSG candidate and exact tests

**Files:**
- Modify: `.ds4/tree/ds4_gpu.h`
- Modify: `.ds4/tree/ds4_metal.m`
- Modify: `.ds4/tree/ds4.c`
- Modify: `.ds4/tree/tests/test_qwen4_kernels.c`
- Create: `$E/performance/q4k-dense-geometry/test_non_apple_fallback.c`
- Export: `patches/qwen35/0054-qwen4-Q4-K-dense-geometry.patch`

**Interfaces:**
- Consumes: existing `ds4_gpu_matmul_quant_tensor(..., weight_type=12u, ...)` classic Q4_K path and the Q4_K arm in `qwen4_gemv_rows()`.
- Produces:
  - `uint32_t ds4_gpu_q4k_classic_nsg(void)`, always 2 for both existing generic classic call sites
  - `uint32_t ds4_gpu_qwen4_q4k_dense_nsg(void)`
  - `int ds4_gpu_qwen4_q4k_dense_enabled(uint32_t in_dim, uint32_t out_dim, uint32_t n_tokens)`
  - `int ds4_gpu_qwen4_q4k_dense_gemv_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, const void *model_map, uint64_t model_size, uint64_t weight_offset, uint64_t row_bytes, uint32_t in_dim, uint32_t out_dim, uint32_t n_tokens)`
  - `DS4_QWEN4_Q4K_DENSE=0|1`, initially default 0
  - `DS4_QWEN4_Q4K_DENSE_NSG=2|4|8`, initially default 4

- [ ] **Step 1: Add the failing isolated test and non-Apple contract**

Add `DS4_TEST_QWEN4_Q4K_DENSE_ONLY` and an Apple-gated `test_qwen4_q4k_dense_geometry()`. Use arena-backed Q4_K weights, the existing `arena_q4_K`/`qwen35_mv_ref` independent double evaluation, and `ds4_gpu_matmul_quant_tensor(..., 12u, ...)` as the byte-exact baseline. Cover T=1/2/3, NSG=2/4/8, representative stock widths `(in_dim,out_dim)=(2048,2048),(2048,4096),(4096,2048)`, and ragged `out_dim=257`. Assert `ds4_gpu_q4k_classic_nsg()==2` and that the candidate accessor equals each requested NSG; NSG=3/16 must snap to an allowed value. Fill the entire `T*out_dim` output with sentinels and verify only the expected per-token windows changed. Pad the ragged weight arena through the maximum row the last threadgroup reads, because the classic shader guards stores but not row reads. Explicit enable is required before promotion and T=4/non-256 inputs are rejected.

Run:

```bash
DS4_TEST_QWEN4_Q4K_DENSE_ONLY=1 devenv shell -- make -C .ds4/tree tests/test_qwen4_kernels
DS4_TEST_QWEN4_Q4K_DENSE_ONLY=1 .ds4/tree/tests/test_qwen4_kernels
```

Expected: build/link fails because the new accessor/wrapper is not implemented.

- [ ] **Step 2: Implement the shared helper and Qwen4 wrapper**

Factor both existing classic host call sites (the ordinary dense path and k-slice path) into a static helper with explicit `nsg`; both retain the canonical generic value 2. Implement the public wrapper and shape/enable/accessor functions, snapping invalid NSG values to 4. Split the `DS4_TENSOR_Q4_K` arm from Q4_0 inside `qwen4_gemv_rows()` and try the wrapper there, so both direct and graph decode projections are covered; verify-mode rows continue to bypass this arm. Add non-Apple inline zero fallbacks and append no shader kernel because the existing classic shader is reused.

- [ ] **Step 3: Run isolated tests and the non-Apple fallback**

Expected: all independent references pass within the existing Q4_K tolerance; every candidate output is byte-identical to generic NSG=2; all guards remain intact. Compile the extracted non-Apple caller with `-U__APPLE__ -Werror` and expect exit 0/fallback 0.

- [ ] **Step 4: Run the complete native kernel suite and commit/export**

Run `devenv shell -- make -C .ds4/tree test-qwen4-kernels`; expect pass. Commit the ds4 scratch change, export patch 0054, update the series ledger, and commit the parent change.

### Task 2: Full-model equality, profiles, and paired promotion decision

**Files:**
- Create: `$E/performance/q4k-dense-geometry/compare_raw_logits.py`
- Create: `$E/performance/q4k-dense-geometry/run_variant_profiles.py`
- Create: `$E/performance/q4k-dense-geometry/run_benchmark.py`
- Create: `$E/performance/q4k-dense-geometry/logit-comparison.json`
- Create: `$E/performance/q4k-dense-geometry/summary.json`
- Create: `$E/performance/q4k-dense-geometry/benchmark.csv`
- Modify on promotion: `.ds4/tree/ds4_metal.m`, `.ds4/tree/tests/test_qwen4_kernels.c`
- Export on promotion: `patches/qwen35/0055-qwen4-default-Q4-K-dense-geometry.patch`

**Interfaces:**
- Consumes: Task 1 wrapper, accessor, environment controls, and exact tests.
- Produces: the default-on/off decision and raw numerical/performance evidence.

- [ ] **Step 1: Prove fixed autoregressive equality**

Build `ds4_prompt_logits` against the candidate. Run generic and candidate arms with identical teacher-forced IDs. Compare all 248,320 values and token IDs. Expected: byte-identical values, argmax 4105, KL 0, max difference 0. Do not continue to performance after any mismatch.

- [ ] **Step 2: Profile NSG=2/4/8 in one binary**

Capture ten-step 2048 decode timelines for each NSG, repeating each variant three times and comparing medians. Require actual encoder `tpt = 32 x NSG x 1` for the selected kernel; an accessor alone does not prove dispatch. Record per-grid `tg` deltas as well as kernel totals, including any small grid that regresses. Confirm stage reconciliation stays below 0.02% and unknown time is zero. Select the fastest repeated median for ABBA; retain raw timelines and JSON summaries.

- [ ] **Step 3: Run seven ABBA pairs per context**

Use `run_benchmark.py` with fresh processes, 128 generated tokens, alternating ABBA order, and `gen_steady_tps`. Unset `DS4_METAL_ENCODER_TIMELINE`, `DS4_QWEN4_TIMING`, and flush overrides in every production arm. Save commands, environments, CSV, logs, all medians, and every pair delta. Do not discard outliers.

- [ ] **Step 4: Apply the predefined decision test-first**

If both contexts pass 1% and 6/7, add the no-override M4-Max default assertion and watch it fail before changing the default; preserve explicit 0/1 and NSG overrides. Export patch 0055. Otherwise keep default off, document rejection, and create no promotion patch.

### Task 3: Final comparison, quality, review, and draft delivery

**Files:**
- Create: `$E/performance/q4k-dense-geometry/VALIDATION.md`
- Modify: `docs/specs/2026-12-04-qwen4-35b-ds4-design.md`
- Modify: `docs/specs/2026-10-24-ds4-patch-series-design.md`
- Modify: draft PR #50 body and review evidence

**Interfaces:**
- Consumes: Task 2 exact numerical and paired-performance result plus the approved parity policy.
- Produces: reconstructed, reviewed, pushed draft evidence with explicit remaining limits.

- [ ] **Step 1: Run final defaults and fresh llama.cpp comparisons**

Run three fresh default processes per context and seven interleaved ds4/llama.cpp pairs per context. Repeat the fixed-logits byte-exact gate at the actual promoted default NSG, which may differ from the initial NSG=4. Claim robust 2048 superiority only if the raw pair distribution supports it; retain every slow outlier.

- [ ] **Step 2: Refresh all gates and quality**

Run the full static gate, 50 shell tests, 290 model-free Python tests with 100% coverage, all reconstructed native suites, non-Apple fallback, and complete ds4-eval/regrade. Record actual counts and incomplete cases. Update the main Qwen4 spec to reference `2026-12-05-qwen4-35b-parity-acceptance-design.md` without marking legacy exact traces passed.

- [ ] **Step 3: Reconstruct and write evidence**

Run `tools/ds4-check.sh --model qwen35`; expect every patch through 0054 and any 0055 to reconstruct. Write `VALIDATION.md` with revisions, tests, logits, raw ABBA, default decision, llama.cpp distributions, quality, and limitations.

- [ ] **Step 4: Review and publish the draft**

Run independent structural and correctness reviews, then the bounded PR review loop. Fix evidenced Critical/Important findings with RED→GREEN tests. Push the branch, post full review reports, update all finding dispositions, and keep PR #50 draft. Do not merge or mark ready.
