# Qwen4-35B M4 Q4_K Down Decode Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Establish a robust llama.cpp decode win by adding an exact word-load Q4_K routed-down kernel and promoting it on M4 Max only after bitwise and seven-pair gates pass.

**Architecture:** Add one candidate kernel behind a stock-shape opt-in predicate. The generic down kernel, grouped path, and Q6_K-specialized path remain unchanged.

**Tech Stack:** C99, Objective-C Metal host dispatch, Metal Shading Language, native C tests, Python evidence tools, `ds4-bench`, `ds4-eval`, ds4 patch tooling.

**Spec:** `docs/specs/2026-12-05-qwen4-35b-m4-moe-down-q4k-decode-design.md`

## Global Constraints

- Worktree: `/Volumes/WD_Black_SN8100/work/satyrn-agent/.worktrees/qwen4-35b-ds4`; `$E` means `/Users/koudai/work/satyrn-handoff/evidence/qwen4-35b`; evidence goes to `$E/performance/moe-down-q4k-decode`.
- Stock GGUF only. No Q4_K mid promotion, generic/grouped rewrite, prefill, Q6_K down, external MTP, CUDA/ROCm, NAX, or multi-GPU changes.
- Before every build/model run, save `lsof | grep -E '\.gguf|libds4'` and stop if nonempty. One model process at a time, `timeout -k 10`, never `--raw-prompt`.
- `DS4_QWEN4_Q4K_DOWN=0` is old and `=1` is candidate. Initial default off; promotion only after both contexts pass.
- Candidate output must be generic-bitwise exact and fixed logits byte-identical.
- Promotion requires at least 1% median improvement with 6/7 pair wins at each context; the threshold is fixed before benchmarking.
- Export/reconstruct through the canonical ds4 tools and keep PR #50 draft.

## Review Focus

- Word-load decode and row/payload bounds, including the last expert/row.
- Original lane map, scale/min decode, `(ds*q-dmin)*y`, accumulation, and simd_sum.
- Shared Q6_K/Q8_0 slots and selected-expert addressing.
- Output reset and guards on every arm; non-Apple predicate fallback.
- Robust llama.cpp comparison using raw distributions, not outliers.

---

### Task 1: Opt-in Q4_K down word-load kernel

**Files:**
- Modify: `.ds4/tree/metal/qwen4.metal` (word-dot helper and candidate kernel)
- Modify: `.ds4/tree/ds4_metal.m` (predicate, enum/name, additive dispatch)
- Modify: `.ds4/tree/ds4_gpu.h` (predicate and non-Apple fallback)
- Test: `.ds4/tree/tests/test_qwen4_kernels.c` (`test_moe_down_q4k_word`)
- Modify: `docs/specs/2026-10-24-ds4-patch-series-design.md`
- Export: `patches/qwen35/0052-qwen4-add-Q4-K-down-word-kernel.patch`

**Interfaces:**
- Consumes: existing down buffers/args and `qwen4_q4k_ds_dmin_word`.
- Produces: `int ds4_gpu_qwen4_moe_down_q4k_enabled(uint32_t weight_type, uint32_t in_dim, uint32_t out_dim, uint32_t n_tokens)` and `kernel_qwen4_moe_down_q4k`.

- [ ] **Step 1: Write failing tests**

Add `test_moe_down_q4k_word(arena_t *a, uint32_t T, uint32_t shared_type)` with Q4_K routed weights, stock in_dim=512/out_dim=2048, slots=8, and Q6_K, Q8_0, or Q4_K shared weights. Compute independent double references for all partials, reset output between arms, and check 16 guards plus generic-bitwise output. Exercise T=1/2/3 with shared Q6_K and T=1 with Q8_0 and Q4_K. Initially unset `DS4_QWEN4_Q4K_DOWN` and require the predicate to be false. Add a forced `DS4_QWEN4_MOE_MV_SPECIALIZE=1` arm requiring generic-bitwise output. Assert rejection for T=4, wrong widths, and other routed types. Keep the function/selector Apple-gated, restore arena/RNG, and free shadows.

- [ ] **Step 2: Verify RED**

Run `DS4_TEST_TMPDIR="$E/tmp" devenv shell -- make -C .ds4/tree test-qwen4-kernels`. Expected: missing predicate compile failure. Save `tests-red.log`.

- [ ] **Step 3: Implement the candidate**

Declare the predicate with a non-Apple inline zero fallback, initially `override >= 0 ? override != 0 : 0` only for routed Q4_K, in_dim=512, out_dim=2048, and T≤3. Append the enum/name after the Q4_K mid entry.

Add `qwen4_row_dot_q4k_word()` using uint d/dmin, uint3 scales, uint2 nibbles, and float4 activation pairs, with the existing lane map and `qwen4_q4k_ds_dmin_word`. Preserve ascending `(ds*q-dmin)*y` accumulation and simd_sum. Add the candidate down kernel with the existing four-simdgroup/two-row geometry and selected/shared addressing. Every shared slot keeps `qwen4_row_dot(db+ebase+row_bytes*r,...)`. The down candidate performs no expert range check, matching the generic down kernel. Do not edit the generic/grouped/Q6_K kernels.

Add an additive candidate branch in `ds4_gpu_qwen4_moe_down_tensor()` before generic dispatch, retaining the existing bindings. Pin candidate geometry explicitly to grid `(out_dim+7)/8` and 128 threads, independent of `DS4_QWEN4_MOE_MV_SPECIALIZE`; the test includes that forced override. Export patch 0052 and update the ledger.

- [ ] **Step 4: Verify focused and reconstructed GREEN**

Run focused tests, export, reconstruct, and run model/host/n-gram/kernel/frontend/session-state suites. Compile the non-Apple fallback with `-U__APPLE__ -Werror`. Save all logs.

- [ ] **Step 5: Commit**

Scratch subject: `qwen4: add Q4_K down word kernel`, with required trailers. Parent subject: `perf(ds4): add Qwen4 Q4_K down word kernel`.

### Task 2: Full logits and production ABBA

**Files:**
- Create: `$E/performance/moe-down-q4k-decode/logit-comparison.json`
- Create: `$E/performance/moe-down-q4k-decode/benchmark.csv`
- Create: `$E/performance/moe-down-q4k-decode/summary.json`
- Create: `$E/performance/moe-down-q4k-decode/run_benchmark.py`

**Interfaces:**
- Consumes: Task 1 candidate and prior evidence tools.
- Produces: numerical and production promotion evidence.

- [ ] **Step 1: Verify full-model logits**

Capture generic/candidate fixed autoregressive logits. Require identical token IDs, argmax 4105, 248320/248320 byte-identical values, KL 0, and maximum difference 0. Stop on any difference.

- [ ] **Step 2: Profile and run seven ABBA pairs**

Capture ten-step and final 50-step profiles at 2048. Run seven fresh-process ABBA pairs at 2048 and 8192 with identical prompts and 128 generated tokens, using `--min-percent 1`. Require at least 1% median improvement and 6/7 wins at each context. Record every raw process and threshold.

- [ ] **Step 3: Report candidate timing**

Confirm `kernel_qwen4_moe_down_q4k` replaces the Q4_K down encoder, with Q6_K/shared and unrelated stages unchanged. Use stage shares for projection and production throughput for promotion.

### Task 3: Default decision and full validation

**Files:**
- Modify on promotion: `.ds4/tree/ds4_metal.m`, `.ds4/tree/tests/test_qwen4_kernels.c`
- Create: `$E/performance/moe-down-q4k-decode/VALIDATION.md`
- Export on promotion: `patches/qwen35/0053-qwen4-default-Q4-K-down-on-M4-Max.patch`

- [ ] **Step 1: Promote test-first only on success**

Add the no-override assertion against `ds4_gpu_device_is_m4_max()`, watch it fail, then change the no-override default to that predicate. Preserve explicit 0/1. Export patch 0053 and update the ledger; otherwise leave default off and create no 0053.

- [ ] **Step 2: Run full verification and final benchmarks**

Run focused/reconstructed native suites, full static gate, 50 shell tests, 290 model-free Python tests with 100% coverage, and non-Apple fallback compile. Run three fresh default processes and fresh pinned llama.cpp processes per context. Claim superiority only if the raw distributions support it.

- [ ] **Step 3: Refresh quality and write evidence**

Run complete `ds4-eval --suite hard-smoke` and regrade. Record all counts. Write the kernel/tests/logits, raw ABBA, default decision, current llama.cpp comparison, quality, and remaining parity/MTP limitations in `VALIDATION.md`.

### Task 4: Independent review and draft PR delivery

**Files:**
- Modify as needed: `docs/specs/2026-10-24-ds4-patch-series-design.md`
- Modify: `$E/performance/moe-down-q4k-decode/VALIDATION.md`
- Modify: draft PR #50 body/review evidence

- [ ] **Step 1: Run independent structural and correctness reviews**

Use thermo-nuclear-code-quality-review for structure and a separate correctness/tests reviewer. Fix Critical/Important findings with RED→GREEN evidence and record Minor/deferred dispositions.

- [ ] **Step 2: Verify delivery state**

Run final gates, reconstruct all patches, confirm clean worktrees/no model holders, and record parent/scratch/llama.cpp commits and environment.

- [ ] **Step 3: Push and run the PR review loop**

Push the branch, update the English PR body, run fresh review rounds up to the cap, post full reports, and record every finding/disposition. Keep PR #50 draft; do not merge or mark ready.
