# Bonsai 2.5 CUDA Performance Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace scalar Bonsai PTQ1_0 CUDA products with correct Q8_1/DP4A MMVQ and tiled MMQ paths, then prove parity and measure the full-model throughput gate from #56.

**Architecture:** Extend the existing vendored `cuda/mmq/` framework with GGML type 143 and one shared PTQ1_0 codec. Route the existing Bonsai tensor entry point through MMVQ for 1-8 tokens and MMQ for wider inputs while retaining scalar fallback code. Reuse the framework's Q8 activation quantization, pooled scratch, and stream ordering.

**Tech Stack:** C11 host oracles, CUDA C++17, DP4A/MMA, the DS4 Makefile and patch-series tools, the pinned Bonsai live C harness, Python only for benchmark aggregation.

**Spec:** `docs/specs/2026-12-05-bonsai-25-cuda-performance-design.md`

## Global Constraints

- Base all work on `873b10f49cb0d7950eb4e9cdc78263025b1b8ed4` in `.worktrees/bonsai-25-cuda-performance`.
- Edit and commit native work in `.ds4/tree`; run `ds4-export` before committing regenerated `patches/qwen35/` files downstream. Do not stage `.ds4/`.
- Preserve the existing `ds4_gpu_bonsai25_ptq1_0_mm_tensor` signature and pre-launch validation contracts.
- Reuse vendored Q8_1 quantization and stream-aware allocation. Do not add another scratch allocator or a llama.cpp runtime backend.
- Do not weaken live parity tolerances or remove existing scalar fallback coverage.
- Keep Q2_0, PQ2_0, Metal, ROCm, and unrelated MMQ type behavior unchanged.
- Do not push, merge, or update the shared PR stack without explicit user approval.

## Review Focus

- Zero or non-finite activation rows must not produce NaNs or invalid integer sums; Task 1 adds a zero-row oracle and keeps the existing non-finite sanitizer.
- The two packed tail bytes contain four rather than five trits; Task 1's level and random-width oracles cover every element position, including positions 120-127.
- Narrow/wide dispatch boundaries and partial final tiles must not read unwritten activation memory; Task 1 tests 1, 2, 4, 8, 31, 32, and 33 rows through the public entry point.
- Pool scratch and model-range mutation must remain ordered and refusal-safe; Task 1 runs the existing grid/refusal and Qwen CUDA suites after dispatch changes.
- A faster kernel can still change near-tie tokens; Task 2 requires zero mismatches on all five live prompts before recording throughput.

---

### Task 1: Q8_1 MMVQ and MMQ PTQ1_0 Products

**Files:**
- Modify: `.ds4/tree/tests/bonsai25_test.h`
- Modify: `.ds4/tree/tests/bonsai25_test.c`
- Modify: `.ds4/tree/tests/test_bonsai25_cuda.c`
- Modify: `.ds4/tree/cuda/mmq/ds4_ggml_stubs.h`
- Modify: `.ds4/tree/cuda/mmq/ggml-common.h`
- Modify: `.ds4/tree/cuda/mmq/common.cuh`
- Modify: `.ds4/tree/cuda/mmq/vecdotq.cuh`
- Modify: `.ds4/tree/cuda/mmq/mmvq.cu`
- Modify: `.ds4/tree/cuda/mmq/mmq.cuh`
- Modify: `.ds4/tree/cuda/mmq/ds4_mmq.h`
- Modify: `.ds4/tree/cuda/mmq/ds4_mmq.cu`
- Modify: `.ds4/tree/ds4_bonsai25_cuda.cuh`
- Regenerate: `patches/qwen35/`

**Interfaces:**
- Consumes: existing `quantize_row_q8_1_cuda`, `quantize_mmq_q8_1_cuda`, `mul_mat_vec_q_switch_type`, and `mul_mat_q_case` framework interfaces.
- Produces: `GGML_TYPE_PTQ1_0 = 143`; `int ds4_mmq_ptq1_0_dense_vec(const void *, const float *, float *, int M, int N, int K, cudaStream_t)` returning 0 on success; `int ds4_mmq_ptq1_0_dense(...)` with the same shape and return contract; independent host reference `bool bonsai25_ptq1_0_q8_product_ref(const unsigned char *, const float *, double *, uint32_t rows, uint32_t cols)`.

- [ ] **Step 1: Write the failing independent Q8_1 oracle and caller tests**

Implement the host reference with 32-value activation blocks, `d = amax / 127`, nearest signed-byte quantization, exact integer `sum(q)`, and the unbiased-trit identity `sum((trit - 1) * q) = sum(trit * q) - sum(q)`. Do not call production codec helpers.

In `test_bonsai25_cuda.c`, use this reference for the real public PTQ entry point. Keep the existing scalar oracle available for fallback tests. Add an exact-zero activation case and retain random coverage for `N = 1, 2, 4, 8, 31, 32, 33`, all 128 trit positions, and the real Bonsai widths. For graph-product checks, read the already validated transformed activation and independently compute the Q8 product from it.

- [ ] **Step 2: Run the focused test and verify RED**

Run:

```bash
tools/ds4-cuda.sh make -C .ds4/tree CUDA_ARCH=sm_86 test-bonsai25-cuda
```

Expected: compilation succeeds and PTQ product assertions FAIL because the current FP32 scalar path does not implement the independent Q8_1 contract. Record the first numerical mismatch; do not proceed on a compile error.

- [ ] **Step 3: Implement shared PTQ1_0 metadata and packed codec**

Add type 143 with 128 values and 28 bytes per block. Implement packed multiplication/byte-permutation trit extraction shared by narrow and wide kernels, including the two four-trit tail bytes. Use unsigned-digit/signed-activation DP4A and exact per-32-block bias correction. Preserve PrismML attribution in the vendored codec comments.

- [ ] **Step 4: Implement MMVQ and route narrow products**

Add the PTQ1_0 vector dot and MMVQ switch cases, explicit dense wrapper, and public declaration. In `ds4_gpu_bonsai25_ptq1_0_mm_tensor`, retain all existing validation before weight-cache mutation, then dispatch `1 <= T <= 8` to `ds4_mmq_ptq1_0_dense_vec`; use the existing scalar kernel only as a guarded fallback.

- [ ] **Step 5: Implement MMQ and route wide products**

Add PTQ1_0 MMQ traits, tile loading, vector arithmetic, explicit instantiation, and dense wrapper. Dispatch `T > 8` to `ds4_mmq_ptq1_0_dense` for supported shapes. Do not silently fall back after a CUDA launch error.

- [ ] **Step 6: Run focused and sibling native tests**

Run:

```bash
tools/ds4-cuda.sh make -C .ds4/tree CUDA_ARCH=sm_86 test-bonsai25-cuda
tools/ds4-cuda.sh make -C .ds4/tree CUDA_ARCH=sm_86 test-qwen35-cuda-quant
tools/ds4-cuda.sh make -C .ds4/tree CUDA_ARCH=sm_86 test-bonsai25-host
```

Expected: all PASS, including zero activations, all trit positions, narrow/wide boundaries, existing refusal checks, and Qwen regressions.

- [ ] **Step 7: Commit and export the native change**

```bash
git -C .ds4/tree add tests/bonsai25_test.h tests/bonsai25_test.c tests/test_bonsai25_cuda.c cuda/mmq ds4_bonsai25_cuda.cuh
git -C .ds4/tree commit -m "perf(ds4): accelerate Bonsai PTQ1_0 CUDA products"
devenv shell ds4-export
devenv shell ds4-check --model qwen35
git add patches/qwen35
git commit -m "perf(ds4): accelerate Bonsai PTQ1_0 CUDA products"
```

Expected: export is clean, reconstruction succeeds, and only intended patch/docs files are staged downstream.

### Task 2: Live Parity and Throughput Acceptance

**Files:**
- Modify if profiling justifies more work: `.ds4/tree/cuda/mmq/` and `.ds4/tree/ds4_bonsai25_cuda.cuh`
- Modify: `docs/reports/bonsai-2-5-27b-validation.md`
- Regenerate if native code changes: `patches/qwen35/`

**Interfaces:**
- Consumes: the Task 1 public tensor entry point and dense wrappers.
- Produces: a repeatable before/after benchmark table with median/range and a documented accept/continue decision against #56.

- [ ] **Step 1: Run the pinned live correctness gate**

Run the existing `tests/test_bonsai25_live` binary with `/tmp/PTQ-copy.gguf`, `tests/e2e/bonsai25/reference.json`, MTP off, and three built-in drafts. Save JSONL under the plan workspace.

Expected: all five prompts pass with zero token mismatches in both modes. If this fails, add a focused reproducing native test, watch it fail, fix the kernel, and rerun Task 1 before benchmarking.

- [ ] **Step 2: Measure one warmup and five passes per final configuration**

For MTP off and three drafts, run one warmup plus five fresh full-model executions. Aggregate total prompt tokens / total prefill time and total generated tokens / total decode time for each pass; report median and range. Use the same RTX 3090, context 4096, greedy seed 1, and 24 generated tokens per prompt as #56.

Expected: machine-readable JSONL and an aggregate table with no cache hits, failed prompts, or truncated generations.

- [ ] **Step 3: Apply the performance gate**

Compare medians with the proposed minima of 244.54 prefill tok/s and 88.36 decode tok/s at three drafts, and with the Task 1 baseline. If below target, inspect activation layout, launch geometry, FWHT, and synchronization in that order; make only correctness-covered optimizations and repeat Steps 1-2. Do not relax the target silently.

Expected: either the target is met, or the remaining gap and evidence requiring explicit author acceptance are recorded.

- [ ] **Step 4: Update the validation report and commit**

Record exact commands, head commits, GPU, compiler, model SHA-256, warmups, median/range, parity, and limitations in `docs/reports/bonsai-2-5-27b-validation.md`.

```bash
git add docs/reports/bonsai-2-5-27b-validation.md
git commit -m "docs(ds4): record Bonsai CUDA performance"
```

Expected: the report distinguishes functional parity from performance acceptance and does not present single-pass results as final.

### Task 3: Full Verification and Branch Review

**Files:**
- Modify only for review findings, with a new failing test first: owning native/test/report files.
- Regenerate for native fixes: `patches/qwen35/`

**Interfaces:**
- Consumes: all Task 1 and Task 2 deliverables.
- Produces: final verification evidence and review dispositions for the complete branch.

- [ ] **Step 1: Run the complete portable gates**

```bash
devenv shell uv run --frozen prek run --all-files --show-diff-on-failure
devenv shell bash tests/ds4_tools_test.sh
devenv shell uv run --frozen pytest tests/e2e/model_free --cov=satyrn_agent --cov-branch --cov-report=term-missing --cov-fail-under=100
```

Expected: static gate PASS, 50 shell tests PASS, 493 model-free tests PASS with 100% coverage.

- [ ] **Step 2: Run native and reconstruction gates**

Run Bonsai host/CUDA/MTP suites, Qwen host/oracle suites, abnormal tests, wheel build, and clean CPU/CUDA `sm_86` reconstruction builds as recorded in the validation report.

Expected: every selected gate PASS; no generated scratch output is staged.

- [ ] **Step 3: Review the whole branch**

Prepare the diff from `873b10f49cb0d7950eb4e9cdc78263025b1b8ed4` and request one fresh-context reviewer if delegation is authorized; otherwise perform a separate self-review and disclose its limits. Grade findings by runtime effect. Fix Critical/Important findings with RED-GREEN tests and record Minor deferrals explicitly.

Expected: no unresolved Critical/Important findings, and every declined or deferred item has an explicit ruling for the author.

- [ ] **Step 4: Commit any fixes and report readiness**

Expected: clean Git status, final benchmark and parity evidence linked in the final response, and no push or merge performed without user approval.
