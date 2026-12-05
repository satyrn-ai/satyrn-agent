# Qwen4-35B M4 HC Up BF16 Decode Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reduce ordinary decode time with an exact BF16 HC up/gate-mix kernel using a 1 KiB threadgroup activation cache and depth-8 register prefetch, promoting the measured NSG on M4 Max only after bitwise and ABBA gates pass.

**Architecture:** Add one candidate kernel behind a shape-aware opt-in predicate and `!pair`. The existing generic/pair dispatch remains the rollback path. T=1/3 and non-pair T=2 use the candidate layout; the existing pair kernel is never replaced or edited.

**Tech Stack:** C99, Objective-C Metal host dispatch, Metal Shading Language, native C tests, Python evidence tools, `ds4-bench`, `ds4-eval`, ds4 patch tooling.

**Spec:** `docs/specs/2026-12-05-qwen4-35b-m4-hc-up-bf16-decode-design.md`

## Global Constraints

- Worktree: `/Volumes/WD_Black_SN8100/work/satyrn-agent/.worktrees/qwen4-35b-ds4`; `$E` means `/Users/koudai/work/satyrn-handoff/evidence/qwen4-35b`; new evidence goes to `$E/performance/hc-up-bf16-decode`.
- Stock GGUF only. Do not change T>3, HC down, other MoE/GDN/attention/output-head code, CUDA/ROCm, NAX, or external MTP.
- Before every build/model run, save `lsof | grep -E '\.gguf|libds4'` and stop if nonempty. One model process at a time, `timeout -k 10`, never `--raw-prompt`.
- `DS4_QWEN4_HC_MIX_BF16=0` is old and `=1` is candidate. `DS4_QWEN4_HC_MIX_BF16_NSG` accepts 4/8/16 (anything else falls back to 4).
- Every candidate variant must be generic-bitwise exact. T=2 uses
  `DS4_QWEN4_NO_HC_PAIR=1` to compare against the single-row reference; no
  pair-vs-single equality is required.
- Promotion requires byte-identical fixed logits and at least 1% median improvement with 6/7 pair wins at each context. The threshold is fixed before benchmarking.
- Export through `ds4-export`, reconstruct with `ds4-check --model qwen35`, and keep PR #50 draft.
- English repository docs/evidence/commits/PR text. Push/update the authorized branch; never merge or mark ready.

## Review Focus

- Activation cache: identical `qwen4_silu(lo/hc)` expression, fp32 storage, and broadcast reads.
- Barrier ordering: fill before the token/d guard, then barrier, then guard/return.
- Arithmetic: ascending r, one accumulator, xor 1/2/4/8/16, and final `/hc` unchanged.
- Host/threadgroup memory: 256 floats and the selected NSG/grid are always supplied.
- Benchmark claims: fresh current llama.cpp results, not the older slower baseline.

---

### Task 1: Opt-in BF16 HC up cache and PF8 kernel

**Files:**
- Modify: `.ds4/tree/metal/qwen4.metal` (candidate kernel)
- Modify: `.ds4/tree/ds4_metal.m` (predicate, enum/name, additive candidate dispatch)
- Modify: `.ds4/tree/ds4_gpu.h` (predicate and non-Apple fallback)
- Test: `.ds4/tree/tests/test_qwen4_kernels.c` (`test_hc_bf16_pf`)
- Modify: `docs/specs/2026-10-24-ds4-patch-series-design.md`
- Export: `patches/qwen35/0046-qwen4-add-BF16-HC-up-prefetch-kernel.patch`

**Interfaces:**
- Consumes: existing HC gate-mix buffers and `qwen4_hc_row_bytes`, existing pair kernel behavior at T=2.
- Produces: `int ds4_gpu_qwen4_hc_mix_bf16_enabled(uint32_t weight_type, uint32_t n_embd, uint32_t n_rank, uint32_t n_hc, uint32_t n_tokens)` and `kernel_qwen4_hc_gate_mix_bf16_pf`.

- [ ] **Step 1: Write the failing focused tests**

Add `test_hc_bf16_pf(arena_t *a, uint32_t T)` with stock E=2048, HC=4, rank=256, BF16 up weights, random xn/lo, 16 output sentinels, and an independent double reference. For each NSG=4/8/16, run env=0 and env=1 with full output reset. Require the independent result and generic-bitwise equality at T=1/3 and at T=2 with `DS4_QWEN4_NO_HC_PAIR=1`. Assert rejection for T=4, other widths/types, and verify the initial default off. Add an isolated `DS4_TEST_QWEN4_HC_BF16_PF_ONLY` hook. Restore arena/RNG state and free shadows.

- [ ] **Step 2: Verify RED**

Run `DS4_TEST_TMPDIR="$E/tmp" devenv shell -- make -C .ds4/tree test-qwen4-kernels`. Expected: missing predicate compile failure. Save `tests-red.log`.

- [ ] **Step 3: Implement the candidate**

Declare the shape-aware predicate with a non-Apple inline zero fallback. Initially return `override >= 0 ? override != 0 : 0` only for BF16, E=2048, HC=4, rank=256, and T≤3. Append the enum/name entry after the existing multi-GEMV BF16 entries.

Add `kernel_qwen4_hc_gate_mix_bf16_pf` with an additive `!pair` candidate branch in `ds4_gpu_qwen4_hc_gate_mix_tensor()`. Fill dynamic `threadgroup float2 *activated [[threadgroup(0)]]` using all threads with `x = lo[token*rank+r]/(float)hc` and `sig = qwen4_sigmoid(x)`, then barrier, then guard token/d. The grid has exactly n_tokens rows, so the fill is in bounds and the token guard must remain after the barrier. Preserve the existing s/lane map, r order, acc and xor operations, sigmoid, xn multiplication, and final `/hc`. Load eight BF16 weights and cached x/sig pairs into registers for full rounds; compute `t = x*wv[i]`, `u = t*sig`, and `acc = acc+u` in ascending order with `#pragma clang fp reassociate(off) contract(off)`, matching the generic single-row non-FMA order. Retain a scalar tail and do not cache post-silu values. Do not change any shared helper or the existing pair kernel.

The candidate dispatch uses grid `(E+nsg-1)/nsg`, n_tokens, `32*nsg` threads, and `n_rank*sizeof(float2)` threadgroup memory (2 KiB). Invalid NSG falls back to 4. Export patch 0046 and update the ledger.

- [ ] **Step 4: Verify focused and reconstructed GREEN**

Run focused tests, export, reconstruct, and run model/host/n-gram/kernel/frontend/session-state suites. Compile the non-Apple fallback with `-U__APPLE__ -Werror`. Save all logs.

- [ ] **Step 5: Commit**

Scratch subject: `qwen4: add BF16 HC up prefetch kernel`, with required trailers. Parent subject: `perf(ds4): add Qwen4 BF16 HC up prefetch kernel`.

### Task 2: NSG selection, full logits, and production ABBA

**Files:**
- Create: `$E/performance/hc-up-bf16-decode/variant-summary.json`
- Create: `$E/performance/hc-up-bf16-decode/logit-comparison.json`
- Create: `$E/performance/hc-up-bf16-decode/benchmark.csv`
- Create: `$E/performance/hc-up-bf16-decode/summary.json`
- Create: `$E/performance/hc-up-bf16-decode/run_benchmark.py`

**Interfaces:**
- Consumes: Task 1 kernel, existing timeline analyzer/stage map, teacher-forced IDs, and prior ABBA driver.
- Produces: fastest exact NSG and objective final-candidate evidence.

- [ ] **Step 1: Screen NSG variants**

Capture ten decode steps for generic and NSG=4/8/16 at 2048. Add `kernel_qwen4_hc_gate_mix_bf16_pf` to the existing positional stage map with the same HC-mix stages as the generic kernel, preserving unknown rejection. Compare per-token candidate encoder time and record all values/medians in `variant-summary.json`.

- [ ] **Step 2: Verify full-model logits**

Capture generic and selected candidate at the fixed autoregressive position. Require identical token IDs, argmax 4105, 248320/248320 byte-identical logits, KL 0, and maximum difference 0. Stop on any difference.

- [ ] **Step 3: Run seven ABBA pairs**

Parameterize the evidence driver with switch/NSG arguments while preserving the Q6_K and HC-down defaults. Run seven fresh-process pairs at 2048 and 8192 with identical prompts and 128 generated tokens. Require at least 1% median improvement and 6/7 pair wins at each context. Save every raw run and the promotion boolean.

- [ ] **Step 4: Reprofile the selected variant**

Capture final 50-step generic/selected profiles at 2048. Report the candidate encoder change separately from production throughput and confirm attention/other-stage records are unchanged.

### Task 3: Default decision and full validation

**Files:**
- Modify on promotion: `.ds4/tree/ds4_metal.m`, `.ds4/tree/tests/test_qwen4_kernels.c`
- Create: `$E/performance/hc-up-bf16-decode/VALIDATION.md`
- Export on promotion: `patches/qwen35/0047-qwen4-default-BF16-HC-up-on-M4-Max.patch`

**Interfaces:**
- Consumes: selected exact NSG and Task 2 gates.
- Produces: M4 Max-only default if earned, otherwise a documented opt-in experiment.

- [ ] **Step 1: Promote test-first only on success**

Add the no-override predicate assertion against `ds4_gpu_device_is_m4_max()`, watch it fail on M4 Max, then change the default to that predicate and the selected NSG. Preserve explicit 0/1. Export patch 0047 and update the ledger; otherwise leave the default off and create no 0047.

- [ ] **Step 2: Run full verification and final benchmarks**

Run focused/reconstructed native suites, full static gate, 50 shell tests, 290 model-free Python tests with 100% coverage, and non-Apple fallback compile. Run three fresh default processes per context and fresh pinned llama.cpp comparisons.

- [ ] **Step 3: Refresh quality**

Run the complete `ds4-eval --suite hard-smoke` with sufficient time, then regrade the trace. Record all counts and the incomplete disclosure.

- [ ] **Step 4: Write validation evidence**

Include the activation/prefetch design, NSG table, bitwise evidence, all ABBA values, final default decision, current llama.cpp comparison, quality, and remaining parity/MTP limitations.

### Task 4: Independent review and draft PR delivery

**Files:**
- Modify as needed: `docs/specs/2026-10-24-ds4-patch-series-design.md`
- Modify: `$E/performance/hc-up-bf16-decode/VALIDATION.md`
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
