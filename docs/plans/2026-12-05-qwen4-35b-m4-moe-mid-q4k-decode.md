# Qwen4-35B M4 Q4_K MoE Mid Decode Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Beat llama.cpp decode throughput by adding an exact word-load/two-block-lookahead Q4_K MoE gate/up mid kernel, promoting it on M4 Max only after generic-bitwise and seven-pair gates pass.

**Architecture:** Add a candidate kernel behind a stock-shape opt-in predicate. The existing per-token and grouped kernels remain rollback/reference paths. NR=2 and the current lane/accumulation order remain unchanged.

**Tech Stack:** C99, Objective-C Metal host dispatch, Metal Shading Language, native C tests, Python evidence tools, `ds4-bench`, `ds4-eval`, ds4 patch tooling.

**Spec:** `docs/specs/2026-12-05-qwen4-35b-m4-moe-mid-q4k-decode-design.md`

## Global Constraints

- Worktree: `/Volumes/WD_Black_SN8100/work/satyrn-agent/.worktrees/qwen4-35b-ds4`; `$E` means `/Users/koudai/work/satyrn-handoff/evidence/qwen4-35b`; new evidence goes to `$E/performance/moe-mid-q4k-decode`.
- Stock GGUF only. No NR=4, shared-slot rewrite, generic `qwen4_row_dot` change, grouped-kernel change, Q4_K down, prefill, CUDA/ROCm, NAX, or external-MTP work.
- Before every build/model run, save `lsof | grep -E '\.gguf|libds4'` and stop if nonempty. One model process at a time, `timeout -k 10`, never `--raw-prompt`.
- `DS4_QWEN4_Q4K_MID_PF=0` is old and `=1` is candidate. `DS4_QWEN4_Q4K_MID_PF_NSG` accepts 1/2/4/8 (anything else falls back to 2).
- Every candidate variant must be generic-bitwise exact and preserve invalid-expert zeroing and the shared Q8_0 slot.
- Promotion requires byte-identical fixed logits and at least 1% median improvement with 6/7 pair wins at each context. The threshold is fixed before benchmarking.
- Export through `ds4-export`, reconstruct with `ds4-check --model qwen35`, and keep PR #50 draft.
- English repository docs/evidence/commits/PR text. Push/update the authorized branch; never merge or mark ready.

## Review Focus

- Word-load decoding: uint d/dmin, uint3 scales, and uint2 nibbles reproduce the same values without crossing row/payload bounds.
- Accumulation: original group/lane map, separate gate/up accumulators, `(ds*q-dmin)*y`, and simd_sum order.
- Lookahead: two-block loads followed by ib/ib+1 replay, with full-tile and odd/ragged fallbacks.
- Invalid/shared slots: invalid experts write zero; non-Q4_K shared slots retain qwen4_row_dot.
- Performance claims: use paired production throughput and current llama.cpp distributions, not instrumented absolute encoder time alone.

---

### Task 1: Opt-in exact Q4_K mid word-load/PF2 kernel

**Files:**
- Modify: `.ds4/tree/metal/qwen4.metal` (candidate kernel)
- Modify: `.ds4/tree/ds4_metal.m` (predicate, enum/name, additive candidate dispatch)
- Modify: `.ds4/tree/ds4_gpu.h` (predicate and non-Apple fallback)
- Test: `.ds4/tree/tests/test_qwen4_kernels.c` (`test_moe_mid_q4k_pf`)
- Modify: `docs/specs/2026-10-24-ds4-patch-series-design.md`
- Export: `patches/qwen35/0050-qwen4-add-Q4_K-mid-prefetch-kernel.patch`

**Interfaces:**
- Consumes: existing `ds4_gpu_qwen4_moe_mid_tensor` buffers/args and the grouped word-load reference.
- Produces: `int ds4_gpu_qwen4_moe_mid_q4k_pf_enabled(uint32_t weight_type, uint32_t in_dim, uint32_t out_rows, uint32_t n_tokens)` and `kernel_qwen4_moe_mid_q4k_pf`.

- [ ] **Step 1: Write the failing focused tests**

Add `test_moe_mid_q4k_pf(arena_t *a, uint32_t T, uint32_t shared_type)` with stock in_dim=2048, out_rows=512, NE=8, slots=8, random x, and valid plus invalid selected IDs. Use Q4_K routed gate/up weights and independent double references. Run T=1/2/3 with stock shared_type=12 and T=1 with Q8_0 fallback. For each NSG=1/2/4/8, run env=0 and env=1 with output reset and 16 guards. Set `DS4_QWEN4_Q4K_MID_NSG` on the generic arm and `DS4_QWEN4_Q4K_MID_PF_NSG` on the candidate arm. Require the independent result and generic-bitwise output; invalid experts must write zero. Assert rejection for T=4, wrong input/output widths, and other routed types. The full-row and odd-block tails are defense-in-depth and are not exercised at the stock shape. Add `DS4_TEST_QWEN4_Q4K_MID_PF_ONLY`; restore arena/RNG and free all shadows.
Keep the test function and selector under `#ifdef __APPLE__` so CUDA still links.

- [ ] **Step 2: Verify RED**

Run `DS4_TEST_TMPDIR="$E/tmp" devenv shell -- make -C .ds4/tree test-qwen4-kernels`. Expected: missing predicate compile failure. Save `tests-red.log`.

- [ ] **Step 3: Implement the candidate**

Declare the shape-aware predicate with a non-Apple inline zero fallback. Initially return `override >= 0 ? override != 0 : 0` only for Q4_K, in_dim=2048, out_rows=512, and T≤3. Append the enum/name after the HC-up entry.

Add `kernel_qwen4_moe_mid_q4k_pf` with the existing `(token,slot)` layout and NR=2. Keep shared/invalid-slot behavior unchanged. Use the grouped reference's word loads for d/dmin, scales, and nibbles, plus float4 activation pairs. Decode scale/min values identically and preserve `group = tiisg/4`, `l = (tiisg%4)*8`, shift, ascending i, separate accumulators, `(ds*q-dmin)*y`, simd_sum, and silu(g)*u. Use a full-tile fast path and guarded row tail. For each full two-block pair, issue both blocks' loads before replaying ib then ib+1; retain a guarded odd-block tail and never cross a row/payload. Do not edit the generic or grouped kernel.

Add an additive candidate dispatch before the existing generic dispatch, with grid `(out_rows + 2*nsg-1)/(2*nsg)`, n_out, n_tokens, and 32*nsg threads. Invalid NSG falls back to 2. Export patch 0050 and update the ledger.

- [ ] **Step 4: Verify focused and reconstructed GREEN**

Run focused tests, export, reconstruct, and run model/host/n-gram/kernel/frontend/session-state suites. Compile the non-Apple fallback with `-U__APPLE__ -Werror`. Save all logs.

- [ ] **Step 5: Commit**

Scratch subject: `qwen4: add Q4_K mid prefetch kernel`, with required trailers. Parent subject: `perf(ds4): add Qwen4 Q4_K mid prefetch kernel`.

### Task 2: NR/NSG sweep, full logits, and production ABBA

**Files:**
- Create: `$E/performance/moe-mid-q4k-decode/variant-summary.json`
- Create: `$E/performance/moe-mid-q4k-decode/logit-comparison.json`
- Create: `$E/performance/moe-mid-q4k-decode/benchmark.csv`
- Create: `$E/performance/moe-mid-q4k-decode/summary.json`
- Create: `$E/performance/moe-mid-q4k-decode/run_benchmark.py`

**Interfaces:**
- Consumes: Task 1 candidate, existing timeline analyzer/stage map, teacher-forced IDs, and prior ABBA driver.
- Produces: fastest exact NSG and objective promotion evidence.

- [ ] **Step 1: Sweep the existing NR/NSG and candidate NSG**

First capture the existing kernel at NR=1/2 and NSG=1/2/4/8 with candidate off. Then capture the candidate at NSG=1/2/4/8. Use ten decode steps at 2048, filter `kernel_qwen4_moe_mid_q4k*` by name, and record values/medians in `variant-summary.json`. Preserve zero unknown time and reconciliation within 10%.

- [ ] **Step 2: Verify full-model logits**

Capture generic and selected candidate at the fixed autoregressive position. Require identical token IDs, argmax 4105, 248320/248320 byte-identical logits, KL 0, and maximum difference 0. Stop on any difference.

- [ ] **Step 3: Run seven ABBA pairs**

Parameterize the evidence driver with switch/NSG arguments while preserving Q6_K and both HC defaults. Run seven fresh-process pairs at 2048 and 8192 with identical prompts and 128 generated tokens. Require at least 1% median improvement and 6/7 pair wins at each context. Run the driver with `--min-percent 1` and record that threshold in the evidence. Save every raw run and the promotion boolean.

- [ ] **Step 4: Reprofile the selected candidate**

Capture final 50-step generic/selected profiles at 2048. Report the candidate encoder change separately from production throughput and confirm unrelated stage records are unchanged.

### Task 3: Default decision and full validation

**Files:**
- Modify on promotion: `.ds4/tree/ds4_metal.m`, `.ds4/tree/tests/test_qwen4_kernels.c`
- Create: `$E/performance/moe-mid-q4k-decode/VALIDATION.md`
- Export on promotion: The originally planned standalone mid-default patch was superseded by the
combined `0053-qwen4-enable-Q4_K-mid-and-down-on-M4-Max.patch`; no separate
0051 default patch exists.

**Interfaces:**
- Consumes: selected exact NSG and Task 2 gates.
- Produces: M4 Max-only default if earned, otherwise a documented opt-in experiment.

- [ ] **Step 1: Promote test-first only on success**

Add the no-override predicate assertion against `ds4_gpu_device_is_m4_max()`, watch it fail on M4 Max, then change the default to that predicate and the selected NSG. Preserve explicit 0/1. The mid-only result does not earn a standalone default patch. Export the combined `0053-qwen4-enable-Q4_K-mid-and-down-on-M4-Max.patch` only after its down partner also passes; otherwise leave the default off.

- [ ] **Step 2: Run full verification and final benchmarks**

Run focused/reconstructed native suites, full static gate, 50 shell tests, 290 model-free Python tests with 100% coverage, and non-Apple fallback compile. Run three fresh default processes per context and fresh pinned llama.cpp comparisons. Claim superiority only if the raw distributions support it.

- [ ] **Step 3: Refresh quality**

Run the complete `ds4-eval --suite hard-smoke` with sufficient time, then regrade the trace. Record all counts and the incomplete disclosure.

- [ ] **Step 4: Write validation evidence**

Include the profile motivation, NR/NSG table, bitwise evidence, all ABBA values, final default decision, current llama.cpp comparison, quality, and remaining parity/MTP limitations.

### Task 4: Independent review and draft PR delivery

**Files:**
- Modify as needed: `docs/specs/2026-10-24-ds4-patch-series-design.md`
- Modify: `$E/performance/moe-mid-q4k-decode/VALIDATION.md`
- Modify: draft PR #50 body/review evidence

**Interfaces:**
- Consumes: clean committed branch and complete evidence.
- Produces: reviewed pushed draft PR update.

- [ ] **Step 1: Run independent structural and correctness reviews**

Use thermo-nuclear-code-quality-review for structure and a separate correctness/tests reviewer. Fix Critical/Important findings with RED→GREEN evidence and record Minor/deferred dispositions.

- [ ] **Step 2: Verify delivery state**

Run final gates, reconstruct all patches, confirm clean worktrees/no model holders, and record parent/scratch/llama.cpp commits and environment.

- [ ] **Step 3: Push and run the PR review loop**

Push the branch, update the English PR body, run fresh review rounds up to the cap, post full reports, and record every finding/disposition. Keep PR #50 draft; do not merge or mark ready.
