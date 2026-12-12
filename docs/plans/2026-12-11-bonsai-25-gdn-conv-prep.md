# Bonsai 2.5 Fused GDN Convolution and Prep Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace Bonsai's separate decode convolution and GDN prep kernels with one byte-equivalent fused kernel that beats the pinned PrismML means.

**Architecture:** A 128-thread `gdn_conv_prep` kernel uses shared raw and activated channel windows, preserves DS4's Q/K reduction order, and writes final Q/K/V once. Bonsai-only public ordinary and verify entries retain exact old-path fallback; generic Qwen and non-CUDA dispatch remain unchanged.

**Tech Stack:** C11, CUDA C++, ds4 native patch workflow, CUPTI, compute-sanitizer, devenv, uv, pytest.

**Spec:** `docs/specs/2026-12-11-bonsai-25-gdn-conv-prep-design.md`

## Global Constraints

- Outer baseline is `0e2e6298baad0fc0a4a660e6e24123084abb6835`; native baseline is `d11f7669010b7ffefe421455d38547329795fc7e`.
- Use `sm_86` through `tools/ds4-cuda.sh`; production shape is `Hk=16`, `Hv=48`, `D=128`, `C=10240`, `K=4`.
- Eligible new launches require `1<=T<=8`, `D=128`, `2<=K<=4`, nonzero heads, and `C%128==0`; all other shapes delegate to the exact old entry before new work.
- Preserve old convolution tap order, SiLU, contiguous four-value-per-lane Q/K reductions, scale formulas, A/B activation, snapshots, saved raw rows, and history behavior byte for byte.
- Do not change generic Qwen public entries, recurrent scan, output norm, commit replay, numerical tolerances, or performance limits.
- Fused-kernel means must be at most **2.866 µs** at one ordinary row and **3.423 µs** at four verify rows, and below **6.778436/7.144104 µs** for the old pairs. Two-row ordinary timing is supplementary, not another stop gate.
- If either strict standalone gate fails, stop, preserve evidence, reset native to the baseline, record the negative result, and do not export.
- Do not claim issue 59 is complete unless fresh full-corpus medians reach **100.39 tok/s** off and **176.71 tok/s** with three drafts.

## Review Focus

- **In-place raw inputs:** all history and raw rows must be read before any output, saved-row, snapshot, or history store; Task 1's early-store mutation pins this.
- **Q versus K normalization:** Q includes the extra `rsqrtf(D)` factor and both use the old lane mapping and shuffle order; Task 1's mixed-magnitude oracle and reduction mutation pin this.
- **Causal state contracts:** ordinary snapshots/final history and verify saved rows/no history write-back must match for every row count; Tasks 1 and 2 pin these, including partial/zero live acceptance.
- **Fallback and backend isolation:** ineligible Bonsai shapes use the old entry, generic Qwen is unchanged, and Apple preprocessing contains no new CUDA call; Tasks 1 and 2 pin dispatch and link-source behavior.
- **Performance accounting:** compare the fused kernel against the old convolution+prep pair, report alpha/beta separately, and reject extra helper launches; Task 2's CUPTI parser and complete-front comparison pin this.

---

### Task 1: Fused Kernel, Bonsai Entries, and Byte Oracle

**Files:**
- Modify: `.ds4/tree/ds4_qwen4_cuda.cuh` near `conv`, `gdn_prep`, and the front helpers
- Modify: `.ds4/tree/ds4_qwen35_cuda.cuh` near the existing verify front
- Modify: `.ds4/tree/ds4_gpu.h` near the existing GDN front declarations
- Test: `.ds4/tree/tests/test_bonsai25_cuda.c` near `check_gdn_front_f32` and `main`

**Interfaces:**
- Consumes: existing alpha/beta projection entries, `conv`, `gdn_prep`, `sum()`, tensor/weight validation, and the CUDA decode stream.
- Produces the two public signatures in the spec:
  `ds4_gpu_bonsai25_gdn_front_tensor(...)` and
  `ds4_gpu_bonsai25_gdn_front_verify_tensor(...)`. Both return nonzero only after the selected old or new path succeeds.

- [x] **Step 1: Add declarations and the failing public-entry oracle**

Add the two declarations exactly as specified. Add `check_gdn_conv_prep()` using production shapes and the exact old ordinary/verify entries as references. Cover `T=1,2,3,4,8`; compare every Q/K/V and A/B byte, final history, both snapshot buffers, saved raw rows, and allocation guards. Include mixed-magnitude rows, zero-valued rows, both snapshot positions, and ineligible `D=64`/`T=9` fallback comparisons. Verify that verify leaves history unchanged.

Add `DS4_TEST_BONSAI25_GDN_FRONT_ONLY=1` to the test dispatcher only. It runs this fixture and exits without changing production dispatch or the normal suite.

- [x] **Step 2: Run the focused oracle and verify RED**

```bash
tools/ds4-cuda.sh make -C .ds4/tree CUDA_ARCH=sm_86 -j12 tests/test_bonsai25_cuda
DS4_TEST_BONSAI25_GDN_FRONT_ONLY=1 .ds4/tree/tests/test_bonsai25_cuda
```

Expected: build/link fails because the two declared public entries have no definitions. Save the log as `gdn-front-red.log` in the ignored evidence directory.

- [x] **Step 3: Implement the shared-window kernel and public entries**

Implement `gdn_conv_prep` with 128 threads, `ceil(C/128)` blocks, and dynamic shared memory for `(K-1+T)*128` raw values, `T*128` activated values, and `T` scales. Load all raw inputs before any store. Compute convolution in the old tap order. For each Q/K block, use four warps over rows, contiguous four-value lane partials, the existing `sum()`, and the old Q/K scale formulas. Write V without normalization and activate A/B only in the first Q block.

Implement both public entries with validation, existing paired-F32/stock alpha/beta selection, exact old-entry fallback for ineligible shapes, and no retry after launch failure. Ordinary writes snapshots/final history; verify writes saved raw rows and never writes history. Do not alter the old public entries.

- [x] **Step 4: Run focused and existing numerical regressions**

```bash
tools/ds4-cuda.sh make -C .ds4/tree CUDA_ARCH=sm_86 -j12 tests/test_bonsai25_cuda tests/test_qwen4_cuda
DS4_TEST_BONSAI25_GDN_FRONT_ONLY=1 .ds4/tree/tests/test_bonsai25_cuda
.ds4/tree/tests/test_bonsai25_cuda
.ds4/tree/tests/test_qwen4_cuda
```

Expected: the focused byte oracle and normal Bonsai suite pass; generic Qwen results are unchanged. Record the previously documented unrelated Q4_K mismatch exactly if it recurs; do not weaken it or claim it fixed.

- [x] **Step 5: Prove the oracle catches the risky mutations**

Temporarily reverse one Q/K lane's four-value accumulation order and rerun the focused test; require a mismatch and restore the code. Temporarily store a normalized Q value before all raw rows are loaded and rerun; require a mismatch or sanitizer-detected race and restore. Save both red logs and the final green log.

Run compute-sanitizer memcheck on the focused test. Expected: `ERROR SUMMARY: 0 errors`.

- [x] **Step 6: Commit the native kernel and oracle**

```bash
git -C .ds4/tree add ds4_gpu.h ds4_qwen4_cuda.cuh ds4_qwen35_cuda.cuh tests/test_bonsai25_cuda.c
git -C .ds4/tree commit -m "perf(ds4): fuse Bonsai GDN convolution and prep"
```

### Task 2: Production Wiring, Dispatch, and Performance Gates

**Files:**
- Modify: `.ds4/tree/ds4.c` near `qwen35_graph_linear_verify` and `qwen4_graph_linear_encode`
- Modify: `.ds4/tree/tests/test_bonsai25_cuda.c` GDN decode-graph fixture
- Amend: native commit from Task 1
- Create only in ignored evidence: `.superpowers/sdd/2026-12-11-bonsai-25-gdn-conv-prep/gdn_front_bench.c` and timing scripts

**Interfaces:**
- Consumes: both public Bonsai entries and their old-path fallback from Task 1.
- Produces: Bonsai-only ordinary/verify production dispatch and strict kernel/live performance evidence.

- [x] **Step 1: Wire Bonsai CUDA calls and update the graph fixture**

Under `!defined(__APPLE__) && !defined(DS4_ROCM_BUILD)`, call the new ordinary entry only for `ds4_model_is_bonsai25()` on the existing `qwen4_graph_fused(g,T)` branch, and the new verify entry only for Bonsai in `qwen35_graph_linear_verify`. Retain the exact old calls for other models and backends; do not add new Apple references. Change the Bonsai GDN graph fixture to encode through the new ordinary entry.

- [x] **Step 2: Verify graph, MTP, generic, and Apple-source behavior**

```bash
tools/ds4-cuda.sh make -C .ds4/tree CUDA_ARCH=sm_86 -j12 \
  test-bonsai25-cuda test-bonsai25-mtp-cuda \
  test-qwen35-cuda-recurrent test-qwen35-cuda-attention test-qwen35-cuda-quant
```

Expected: ordinary graph capture/replay passes with the fused kernel; verify captures no GDN graph; full/partial/zero acceptance, commit replay, counters, and exact tokens pass; generic Qwen suites retain their old behavior. Audit Apple-preprocessed source for the two new symbol names: declarations may remain, but no call site may occur. Do not claim a macOS link/runtime run on the Linux host.

- [x] **Step 3: Run strict standalone CUPTI gates**

Build the ignored harness against the real old and new public entries at production shape. Measure one-row ordinary and four-row verify fronts with fresh interleaved warm samples; also record two-row ordinary timing as supplementary evidence without applying the one-row PrismML limit. Parse `conv + gdn_prep` or `conv_verify + gdn_prep` as the old pair, `gdn_conv_prep` as the new fused kernel, and alpha/beta separately. Require no additional helper kernel and a faster complete public front at both strict-gate shapes.

Expected: one-row ordinary and four-row verify fused means are at most `2.866/3.423 µs` and below `6.778436/7.144104 µs`. If either strict-gate shape fails, stop here, preserve evidence, reset native to `d11f7669010b7ffefe421455d38547329795fc7e`, record the negative result in the spec/plan, and do not export.

- [ ] **Step 4: Run live parity and five-run throughput gates**

Run full-corpus parity and one warm-up plus five measured uninstrumented executions per mode, three drafts when enabled. Reuse the previous stage's harness and record commands/logs in the ignored evidence directory.

Expected: exact 24-token continuations, selected-log-probability bounds, stable MTP counters, and fresh decode medians above `83.641 tok/s` off and `159.681 tok/s` on. Record every run and range; do not discard outliers or claim the full `100.39/176.71` targets unless measured.

- [ ] **Step 5: Amend the single native change**

```bash
git -C .ds4/tree add ds4.c tests/test_bonsai25_cuda.c
git -C .ds4/tree commit --amend --no-edit
```

### Task 3: Regression Evidence, Export, Review, and Outer Commit

**Files:**
- Modify: `docs/reports/bonsai-2-5-27b-validation.md`
- Modify: `docs/specs/2026-12-11-bonsai-25-gdn-conv-prep-design.md` status/evidence
- Modify: `docs/plans/2026-12-11-bonsai-25-gdn-conv-prep.md` checkboxes/evidence
- Create: `patches/qwen35/0050-*.patch`

**Interfaces:**
- Consumes: the amended native commit and all Task 1/2 evidence.
- Produces: reconstructed patch `0050`, an updated issue 59 report, and one outer Conventional Commit.

- [ ] **Step 1: Run native and sanitizer regressions**

Run Qwen host/oracle/graph, Qwen CUDA quant/recurrent/attention, Qwen4 CUDA, Bonsai host/CUDA/MTP CUDA, and compute-sanitizer memcheck on the focused front and model-backed MTP path. Expected: all applicable suites pass and memcheck reports zero errors; record unrelated pre-existing limitations exactly.

- [ ] **Step 2: Export and reconstruct patch 0050**

```bash
devenv shell -- ds4-export
devenv shell -- ds4-export
devenv shell -- ds4-check --model qwen35
```

Expected: one new patch with `Reference`, `Upstream`, `Native-change`, `Retire-when`, final native hash in `From`, and `Carried-commits`; the second export is byte-idempotent; pristine CPU and explicit `sm_86` CUDA reconstruction pass.

- [ ] **Step 3: Run outer gates and document the measured decision**

```bash
uv run --frozen prek run --all-files --show-diff-on-failure
bash tests/ds4_tools_test.sh
uv run --frozen pytest tests/e2e/model_free \
  --cov=satyrn_agent --cov-branch --cov-report=term-missing \
  --cov-fail-under=100
```

Expected: all static hooks pass, shell 50/50 passes, and model-free tests retain 100% statement/branch coverage. Append correctness, kernel, live benchmark, and remaining-gap evidence to the validation report. Mark the spec and plan complete without claiming issue 59 is done unless both full targets pass.

- [ ] **Step 4: Obtain fresh review and resolve findings**

Dispatch a fresh read-only `reviewer` with the spec, plan, complete native diff, exported patch, and validation evidence. Address every critical/important finding, rerun affected gates, and re-review amendments. No production test-only seam is acceptable.

- [ ] **Step 5: Commit the outer change**

Stage only the patch series, this spec, this plan, and the validation report. Use:

```bash
git commit -m "perf(ds4): fuse Bonsai GDN convolution and prep"
```

Verify clean outer and native worktrees. Do not push or open a PR.

## Stop outcome: standalone gate rejected the experiment

Task 2 Step 3 failed at both required shapes. With fresh 100-sample CUPTI
measurements and device-resident weights, ordinary T=1 fused at `3.746940 µs`
against the `2.866 µs` limit. Verify T=4 fused at `7.354280 µs` against the
`3.423 µs` limit and was `1.354190 µs` slower than the old pair. Supplementary
ordinary T=2 fused at `5.019230 µs` versus `5.538560 µs` for the old pair.

The native tree was reset to `d11f7669010b7ffefe421455d38547329795fc7e`.
Task 2 Steps 4 and 5 and all of Task 3 were not run: no live throughput claim,
native amend, patch `0050`, reconstruction, or fresh export review exists.
The negative result is recorded in the spec and validation report instead.
