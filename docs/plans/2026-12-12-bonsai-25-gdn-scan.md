# Bonsai 2.5 Eight-Lane GDN Scan Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a byte-exact eight-lane GDN scan and retain only the ordinary/verify dispatches that pass strict standalone and live performance gates.

**Architecture:** Keep the existing generic scan and public entries. Add a D=128 L8 kernel that regroups DS4's exact old partial sums, then dispatch ordinary T=1 and verify T=4 internally with environment fallbacks. Measure both candidates in one native build; export verify-only or verify-plus-ordinary according to the approved gates.

**Tech Stack:** C/C++ CUDA, NVCC `sm_86`, CUPTI, Python standard-library evidence analysis, native C test binaries, ds4 patch tooling.

**Spec:** `docs/specs/2026-12-12-bonsai-25-gdn-scan-design.md`

## Global Constraints

- Native baseline: `d11f7669010b7ffefe421455d38547329795fc7e`.
- Production shapes: `Hk=16,Hv=48,D=128`; candidate dispatches only for ordinary `T=1` and verify `T=4`.
- Preserve output, state, snapshots, guards, recurrence order, and reduction bytes. Do not copy PrismML's different lane mapping.
- No public tensor API change, state-layout change, BF16/MMA, graph rewrite, commit fusion, output-norm fusion, or Apple/Metal call site.
- Verify promotion requires mean ratio `<=0.90`; ordinary dispatch requires `<=0.95`; both require the normative bootstrap upper bound `<1.0`.
- Export only after applicable live gates, regressions, pristine reconstruction, and fresh review. Issue 59 targets remain `100.39/176.71 tok/s`.
- Coordinate with `ds4-py` before native CUDA builds or GPU runs. Keep raw commands and logs in `.superpowers/sdd/2026-12-12-bonsai-25-gdn-scan/`.

## Review Focus

- **Lane regrouping:** old lanes `n,n+8,n+16,n+24` must retain their inner-loop and reduction bytes; Task 1 uses mixed-magnitude oracles and deliberate grouping/reduction mutations.
- **Snapshot/state ownership:** optional snapshots occur after the requested token and verify never writes its source state; Task 1 compares all bytes and guards.
- **Fallback boundaries:** D!=128, T!=1/4, unaligned pointers, and environment-disabled calls must use `gdn_scan`; Task 1 checks public-entry behavior and CUPTI names.
- **Graph/MTP semantics:** ordinary capture/replay remains valid, verify captures no GDN graph, and commit replay/counters stay exact; Task 2 runs the graph and model-backed suites.
- **Masked performance regressions:** verify and ordinary are promoted independently; Tasks 2 and 3 use separate standalone gates and A/B/C live comparisons.

---

### Task 1: Exact L8 Kernel, Public-Entry Oracles, and Measurement Dispatch

**Files:**
- Modify: `.ds4/tree/ds4_qwen4_cuda.cuh` near `sum`, `gdn_scan`, and `ds4_gpu_qwen4_gdn_scan_tensor`
- Modify: `.ds4/tree/ds4_qwen35_cuda.cuh` near `ds4_gpu_qwen35_gdn_scan_verify_tensor`
- Test: `.ds4/tree/tests/test_qwen4_kernels.c` near existing GDN scan tests and dispatcher
- Test: `.ds4/tree/tests/test_bonsai25_cuda.c` near `check_gdn_scan_verify_f32` and dispatcher
- Create: `.ds4/tree/third_party/yukon-cudafast/LICENSE`
- Create only in ignored evidence: `gdn_scan_bench.c`, CUPTI parser, and focused logs under `.superpowers/sdd/2026-12-12-bonsai-25-gdn-scan/`

**Interfaces:**
- Consumes: existing `ds4_gpu_qwen4_gdn_scan_tensor(...)` and `ds4_gpu_qwen35_gdn_scan_verify_tensor(...)`; signatures and return conventions stay unchanged.
- Produces: `gdn_scan_l8<WRITE>` with a distinct CUPTI name; global fallback `DS4_QWEN4_NO_GDN_L8`; ordinary-only fallback `DS4_QWEN4_NO_GDN_L8_ORDINARY`.

- [x] **Step 1: Add failing ordinary/verify oracles and dispatch checks**

Add `DS4_TEST_QWEN4_GDN_SCAN_ONLY=1` and `DS4_TEST_BONSAI25_GDN_SCAN_ONLY=1` fixtures. Use identical inputs and separate buffers through the existing public entries, toggling only the environment fallbacks. Cover ordinary T=1 with no/one/two snapshots, mixed-magnitude values, zero rows, state/output/guards, D=64, T=2, unaligned input, and forced fallback. Cover verify T=4 output, unchanged source state, guards, D=64, T!=4, and forced fallback.

Reuse the CUPTI setup from `.superpowers/sdd/2026-12-11-bonsai-25-gdn-conv-prep/gdn_front_bench.c` and extend the ignored harness to require `gdn_scan_l8` on eligible measurement calls and `gdn_scan` on each fallback. Do not add a public test entry or production result counter.

- [x] **Step 2: Run the focused gate and verify RED**

```bash
tools/ds4-cuda.sh make -C .ds4/tree CUDA_ARCH=sm_86 -j12 \
  tests/test_qwen4_cuda tests/test_bonsai25_cuda
DS4_TEST_QWEN4_GDN_SCAN_ONLY=1 .ds4/tree/tests/test_qwen4_cuda
DS4_TEST_BONSAI25_GDN_SCAN_ONLY=1 .ds4/tree/tests/test_bonsai25_cuda
# Build and run the ignored CUPTI dispatch harness.
```

Expected: old/old byte comparisons are stable, but the combined gate FAILS because no eligible call produces `gdn_scan_l8`. Save `gdn-scan-red.log` and the CUPTI records.

- [x] **Step 3: Implement the exact D=128 L8 kernel and provenance**

Implement the spec's 128-thread layout: eight blocks per value head, four columns per warp, one column per eight-lane group, and 16 state floats per lane. Map `key_row(m,i)=4*n+32*m+i`; stage K and four rows of 16 outputs in static shared memory; use `__launch_bounds__(128)` and aligned float4 accesses where eligible.

Use `__fadd_rn((p0+p2),(p1+p3))` followed by xor 4/2/1. Preserve the existing decay, update, delta, output, snapshot, and WRITE statements exactly. Add the PrismML/Yukon revision comment and upstream MIT license without copying PrismML's row mapping.

- [x] **Step 4: Enable both measurement dispatches with narrow fallback**

In the ordinary public entry select L8 only for D=128/T=1, aligned pointers, and both environment switches unset. In verify select L8 only for D=128/T=4, aligned pointers, and the global switch unset. Evaluate switches per dispatch. Leave every other shape and the generic kernel unchanged. Do not modify ds4.c, ds4_gpu.h, or Apple preprocessing.

- [x] **Step 5: Run focused green, mutation, and sanitizer checks**

Rerun Step 2, then repeat with one deliberate wrong-lane grouping and one reduction-order mutation. Each mutation must fail the byte oracle; restore the exact implementation and rerun green. Run both focused fixtures under compute-sanitizer memcheck.

Expected: eligible/fallback CUPTI names are correct, every byte and guard matches, both mutations fail as intended, restored tests pass, and memcheck reports zero errors. Save build/register/SASS evidence; treat any compiler spill as a performance defect to fix before timing.

- [x] **Step 6: Commit the native measurement implementation**

```bash
git -C .ds4/tree add ds4_qwen4_cuda.cuh ds4_qwen35_cuda.cuh \
  tests/test_qwen4_kernels.c tests/test_bonsai25_cuda.c \
  third_party/yukon-cudafast/LICENSE
git -C .ds4/tree commit -m "perf(ds4): add exact eight-lane GDN scan"
```

### Task 2: Standalone Gates and Final Production Dispatch

**Files:**
- Amend: native Task 1 commit, limited to the two CUDA headers and dispatch expectations in the two test files
- Create only in ignored evidence: timing analyzer, raw nanosecond durations, bootstrap results, and CUPTI logs

**Interfaces:**
- Consumes: both candidates and fallback controls from Task 1.
- Produces: either verify-only export dispatch or verify-plus-ordinary dispatch, with a reproducible standalone decision.

- [x] **Step 1: Run the normative CUPTI timing experiment**

Measure `gdn_scan` and `gdn_scan_l8` through the real public entries at production shape. Use nine warmups per arm and 21 measured pairs for ordinary T=1 and verify T=4, alternating order and resetting identical state. Record ordinary T=2 only as an unchanged-fallback check.

Implement the spec exactly with `random.Random(59)`, 10,000 paired index resamples, ratio of resampled mean durations, sorted element 9499, and no interpolation or NumPy dependency. Save the analyzer and all raw durations.

- [x] **Step 2: Apply the strict stop/promotion rules**

Expected verify: mean ratio `<=0.90` and upper bound `<1.0`. If verify fails, stop this plan, preserve evidence, reset native to `d11f7669010b7ffefe421455d38547329795fc7e`, record the negative result in the spec/plan/report, and do not export or run live acceptance.

Expected ordinary promotion: mean ratio `<=0.95` and upper bound `<1.0`. If ordinary fails, remove only its L8 dispatch, ordinary-only fallback, and obsolete L8 dispatch expectation; retain its old-path fallback tests. If ordinary passes, retain both candidates and both fallback controls. Do not relax either threshold.

- [x] **Step 3: Verify final dispatch, graph, MTP, and generic behavior**

```bash
tools/ds4-cuda.sh make -C .ds4/tree CUDA_ARCH=sm_86 -j12 \
  test-bonsai25-cuda test-bonsai25-mtp-cuda test-bonsai25-mtp \
  test-qwen35-cuda-recurrent test-qwen35-cuda-attention test-qwen35-cuda-quant
```

Expected: final eligible/fallback CUPTI names match the export decision; ordinary graph capture/replay passes; verify captures no GDN graph; full/partial/zero acceptance, commit replay, counters, exact tokens, host/model-backed MTP, and generic Qwen suites pass. Audit preprocessed Apple source for no new L8 reference or call site; do not claim a macOS run.

- [x] **Step 4: Amend the single native change**

```bash
git -C .ds4/tree add ds4_qwen4_cuda.cuh ds4_qwen35_cuda.cuh \
  tests/test_qwen4_kernels.c tests/test_bonsai25_cuda.c
git -C .ds4/tree commit --amend --no-edit
```

Tasks 1 and 2 measured a temporary both-dispatch candidate. Task 3 rejected
ordinary L8 through the B/C live gate. Final native commit `d43024a3` and patch
`0050` therefore contain verify-only dispatch. The completed checkboxes above
record the measurement work, not ordinary promotion.

### Task 3: Live Acceptance, Export, Review, and Outer Commit

**Files:**
- Modify: `docs/reports/bonsai-2-5-27b-validation.md`
- Modify: `docs/specs/2026-12-12-bonsai-25-gdn-scan-design.md` outcome/evidence
- Modify: `docs/plans/2026-12-12-bonsai-25-gdn-scan.md` checkboxes/outcome
- Create on pass only: `patches/qwen35/0050-*.patch`

**Interfaces:**
- Consumes: amended native commit, final A/B/C configurations, and all prior evidence.
- Produces: reconstructed patch `0050`, measured issue 59 report, and one outer Conventional Commit; a rejected experiment instead produces only negative-result documentation.

- [x] **Step 1: Run isolated live parity and five-pair throughput gates**

Reuse the previous stage's live corpus harness and save exact commands/logs. Define A=all old, B=verify L8 only, C=verify+ordinary. Alternate five fresh pairs for A/B with three drafts; add A/C MTP-off and B/C three-draft pairs only if ordinary passed standalone. Run an MTP-off correctness regression for verify-only export.

Expected: exact 24-token continuations, selected-log-probability bounds, stable MTP counters, and improved fresh medians in every applicable comparison. Report historical `83.641/159.681 tok/s` and full targets `100.39/176.71 tok/s` without substituting them for fresh A/B/C gates. If ordinary fails either live comparison, retain B; if verify fails A/B, stop and record the rejection without export.

- [x] **Step 2: Run complete native and sanitizer regressions**

Run Qwen host/oracle/graph, Qwen CUDA quant/recurrent/attention, Qwen4 CUDA, Bonsai host/CUDA/MTP CUDA/model-backed MTP, and memcheck on the focused scan and model-backed MTP path.

Expected: all applicable suites pass and memcheck reports zero errors. Record unrelated pre-existing limitations exactly; do not weaken tests or claim to fix unrelated failures.

- [x] **Step 3: Export and reconstruct patch 0050**

```bash
devenv shell -- ds4-export
devenv shell -- ds4-export
devenv shell -- ds4-check --model qwen35
```

Expected: one new patch with `Reference`, `Upstream`, `Native-change`, `Retire-when`, final native hash in `From`, and `Carried-commits`; second export is byte-idempotent; pristine CPU and explicit `sm_86` CUDA reconstruction pass. On rejection, skip this step and reset native to the baseline instead.

- [x] **Step 4: Run outer gates and record the measured outcome**

```bash
uv run --frozen prek run --all-files --show-diff-on-failure
bash tests/ds4_tools_test.sh
uv run --frozen pytest tests/e2e/model_free \
  --cov=satyrn_agent --cov-branch --cov-report=term-missing \
  --cov-fail-under=100
```

Expected: all static hooks pass, shell 50/50 passes, and model-free tests retain 100% statement/branch coverage. Append correctness, standalone ratios/confidence bounds, live distributions, dispatch scope, and remaining-gap evidence to the report. Mark the spec/plan complete or rejected without closing issue 59 unless both full targets pass.

- [x] **Step 5: Obtain fresh whole-change review and resolve findings**

Dispatch a fresh read-only `reviewer` with the spec, plan, complete native diff or rejection evidence, exported patch when present, and validation report. Address every critical/important finding, rerun affected gates, and re-review amendments. No production test-only seam, numerics relaxation, or performance-gate waiver is acceptable.

- [x] **Step 6: Commit the outer result and verify cleanliness**

On pass, stage only patch `0050`, this spec, this plan, and the validation report:

```bash
git commit -m "perf(ds4): optimize Bonsai GDN scan"
```

On rejection, stage only the three documentation files and use `docs(ds4): record rejected GDN scan experiment`. Verify clean outer and native worktrees, with native at `d11f7669` after rejection. Do not push or open a PR.
