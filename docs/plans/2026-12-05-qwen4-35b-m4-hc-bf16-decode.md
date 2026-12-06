# Qwen4-35B M4 HC BF16 Decode GEMV Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reduce ordinary Qwen4 decode time with exact row-parallel and register-prefetch BF16 HC down kernels, then promote the best measured variant on M4 Max only if numerical and seven-pair throughput gates pass.

**Architecture:** Keep `ds4_gpu_qwen4_multi_gemv_tensor()` and all graph code unchanged. Add two stock-shape kernels behind a shape-aware opt-in predicate, derive NSG at dispatch, and retain the generic multi-GEMV path for every rejected shape and for rollback.

**Tech Stack:** C99, Objective-C Metal host dispatch, Metal Shading Language, native C tests, Python evidence tools, `ds4-bench`, `ds4-eval`, ds4 patch tooling.

**Spec:** `docs/specs/2026-12-05-qwen4-35b-m4-hc-bf16-decode-design.md`

## Global Constraints

- Worktree: `/Volumes/WD_Black_SN8100/work/satyrn-agent/.worktrees/qwen4-35b-ds4`; `$E` means `/Users/koudai/work/satyrn-handoff/evidence/qwen4-35b`; new evidence goes to `$E/performance/hc-bf16-decode`.
- Stock GGUF only. Do not change other shapes/types, prefill (`T > 3`), attention multi-output, gate-mix, MoE, GDN, output head, CUDA/ROCm, NAX, or external MTP.
- Before every build/model run, save `lsof | grep -E '\.gguf|libds4'` and stop if nonempty. One model process at a time, `timeout -k 10`, never `--raw-prompt`.
- Initial default is generic. `DS4_QWEN4_BF16_GEMV=0` is old and `=1` is candidate; `DS4_QWEN4_BF16_GEMV_NSG` is 1/2/4/8 (default 8); `DS4_QWEN4_BF16_GEMV_PF` is 1/4 (default 4).
- Every candidate variant must be generic-bitwise exact. Promotion requires fixed-logit equality and the seven-pair gate at both contexts.
- Export through `ds4-export`, reconstruct with `ds4-check --model qwen35`, update the ledger, and keep PR #50 draft.
- English repository docs/evidence/commits/PR text. Push/update the already-authorized branch; never merge or mark ready.

## Review Focus

- Shape/token gate: only BF16, one output, 8192×256, T≤3; all others use generic dispatch.
- NSG geometry: derived NSG and grid cover every row exactly once, with no stale-row reuse.
- PF arithmetic: identical four-term order and one accumulator, with no vector dot or reassociation.
- Output reset/guards: every arm must write every output and preserve 16 sentinels.
- Measurement: variant selection uses encoder timing; final claims use production `gen_steady_tps`, not instrumented throughput.

---

### Task 1: Opt-in row-parallel and U=4 BF16 kernels

**Files:**
- Modify: `.ds4/tree/metal/qwen4.metal` (baseline and PF4 kernels/helper)
- Modify: `.ds4/tree/ds4_metal.m` (predicate, enum/name, kernel/geometry dispatch)
- Modify: `.ds4/tree/ds4_gpu.h` (shape-aware predicate and non-Apple fallback)
- Test: `.ds4/tree/tests/test_qwen4_kernels.c` (`test_bf16_gemv_rows`)
- Modify: `docs/specs/2026-10-24-ds4-patch-series-design.md`
- Export: `patches/qwen35/0042-qwen4-add-BF16-decode-row-parallel-kernels.patch`

**Interfaces:**
- Consumes: existing multi-GEMV buffers/args, `qwen4_row_dot`, `ds4_gpu_device_is_m4_max()`.
- Produces: `int ds4_gpu_qwen4_bf16_gemv_enabled(uint32_t n_out, uint32_t type, uint32_t in_dim, uint32_t out_rows, uint32_t n_tokens)` plus `kernel_qwen4_multi_gemv_bf16` and `kernel_qwen4_multi_gemv_bf16_pf4`.

- [ ] **Step 1: Write the failing focused tests**

Implement `test_bf16_gemv_rows(arena_t *a, uint32_t T)` with one BF16 256×8192 matrix, random inputs, and 16 output guards. Compute an independent double reference. For each NSG/PF pair, run generic env=0 and candidate env=1, reset outputs between arms, require the independent result and generic-bitwise equality, and assert the predicate. Assert rejection for T=4, 4096 inputs, 255 rows, two outputs, and Q8_0. Initially assert the no-override default is off; add the device-relative assertion only with promotion. Save arena offset/random state as in the Q6_K tests.

- [ ] **Step 2: Verify RED**

After a holder check, run `DS4_TEST_TMPDIR="$E/tmp" devenv shell -- make -C .ds4/tree test-qwen4-kernels`. Expected: missing predicate compile failure. Save `tests-red.log`.

- [ ] **Step 3: Implement the predicate and kernels**

Declare the shape-aware predicate under Apple with a non-Apple inline zero fallback. Initially return `override >= 0 ? override != 0 : 0` only when all five shape conditions hold. Append baseline and PF4 enum/name entries after the Q6_K down entries.

Use `row = tgpig.x * (ntg.x/32) + sgitg`, with early row/token guards and the existing output mapping. Baseline calls `qwen4_row_dot(w0 + row*row_bytes[0], xt, args.types[0], in_dim, tiisg)`. PF4 uses a separate inline that loads four iterations into registers and replays the exact four BF16-to-float terms in their original order into one accumulator, then performs the same `simd_sum` while
preserving generic default FP contraction. `contract(off)` was evaluated and
rejected because it changed the generic rounding; the unmodified replay is
bitwise exact in every NSG/PF arm. Do not edit `qwen4_row_dot`, split
accumulators, use vector dot, or add a wide load with stronger alignment
assumptions.

Dispatch baseline for PF=1 and PF4 for PF=4 with grid `(out_rows+nsg-1)/nsg` and `32*nsg` threads. Keep generic dispatch for rejected shapes and validate the allowed sets explicitly: NSG is 1, 2, 4, or 8 (anything else falls back to 8); PF is 1 or 4 (anything else falls back to 4). Export patch 0042 and update the ledger.

- [ ] **Step 4: Verify focused and reconstructed GREEN**

Run the focused suite, export, reconstruct, and run model/host/n-gram/kernel/frontend/session-state suites. Compile the non-Apple fallback with `-U__APPLE__ -Werror`. Save GREEN logs.

- [ ] **Step 5: Commit**

Scratch subject: `qwen4: add BF16 decode row parallel kernels`, with required trailers. Parent subject: `perf(ds4): add Qwen4 BF16 decode row parallel kernels`.

### Task 2: Variant profiling, full logits, and production ABBA

**Files:**
- Create: `$E/performance/hc-bf16-decode/variant-summary.json`
- Create: `$E/performance/hc-bf16-decode/logit-comparison.json`
- Create: `$E/performance/hc-bf16-decode/benchmark.csv`
- Create: `$E/performance/hc-bf16-decode/summary.json`
- Create: `$E/performance/hc-bf16-decode/run_benchmark.py`

**Interfaces:**
- Consumes: Task 1 kernels, existing timeline analyzer/stage map, teacher-forced IDs, and ABBA driver pattern from `performance/q6k-decode-down`.
- Produces: measured NSG/PF choice and objective final-candidate evidence.

- [ ] **Step 1: Screen NSG/PF variants at 2048**

Capture ten decode steps for generic and each of the eight candidate NSG/PF combinations using the same binary/prompt. The existing positional substring covers the new kernel name. Require zero unknown time and reconciliation within 10%. Compare HC-down encoder time (grid `32x1x1` plus the candidate name) and record medians in `variant-summary.json`. Select the fastest exact variant, preferring NSG=8/PF=4 on a tie; do not run seven-pair benchmarks for every variant. Filter the generic arm's HC-down records by kernel name plus `32x1x1` grid, but filter each candidate arm by its unique candidate kernel name only—`32x1x1` is valid only for NSG=8 and would otherwise discard six combinations.

- [ ] **Step 2: Verify full-model numerical equality**

Build the current `ds4_prompt_logits`, capture env=0 and the selected candidate at the fixed autoregressive position, and require identical token IDs, argmax 4105, all 248320 logits bitwise identical, KL 0, and maximum difference 0. Save `logit-comparison.json`; stop on any difference.

- [ ] **Step 3: Run seven ABBA pairs at both contexts**

Parameterize the evidence driver with `--switch DS4_QWEN4_BF16_GEMV`, `--nsg`, and `--pf`, while preserving the Q6_K default. Run seven fresh-process pairs at 2048 and 8192 with 128 generated tokens and no timeline/timing variables. Record all rows, medians, pair changes, and promotion booleans. Require at least 5% median improvement and 6/7 pair wins at each context.

- [ ] **Step 4: Capture final 50-step profiles**

Reprofile generic and selected candidate at 2048 with 50 steps. Report the HC-down and total MoE/HC encoder changes separately from production throughput. Confirm candidate dispatches use `kernel_qwen4_multi_gemv_bf16` or `_pf4` and attention multi-output records remain unchanged.

### Task 3: Default decision and full validation

**Files:**
- Modify on promotion: `.ds4/tree/ds4_metal.m`, `.ds4/tree/tests/test_qwen4_kernels.c`
- Create: `$E/performance/hc-bf16-decode/VALIDATION.md`
- Export on promotion: `patches/qwen35/0043-qwen4-default-BF16-decode-on-M4-Max.patch`

**Interfaces:**
- Consumes: selected exact variant and objective Task 2 gates.
- Produces: M4 Max-only default if earned, otherwise a documented opt-in experiment.

- [ ] **Step 1: Promote test-first only on success**

On success, add the no-override assertion `enabled(stock_args...) == ds4_gpu_device_is_m4_max()`, watch it fail on M4 Max, then change the no-override default to that device predicate. Explicit 0/1 remains device-independent. Export patch 0043 and update the ledger; otherwise leave the default off and create no 0043.

- [ ] **Step 2: Run full verification and final default benchmarks**

Run focused/reconstructed native suites, static gate, 50 shell tests, 290 model-free Python tests with 100% coverage, and non-Apple fallback compile. Run three fresh default processes per context and compare with llama.cpp without claiming parity.

- [ ] **Step 3: Refresh quality**

Run `ds4-eval -m MODEL --suite hard-smoke --trace $O/eval-hard-smoke.trace` with sufficient time for all 12 cases, then regrade. Record passed/failed/incomplete/unknown/parse-error counts.

- [ ] **Step 4: Write validation evidence**

Include HC-down profile motivation, NSG/PF table, selected variant, bitwise results, every ABBA value, final default decision, quality, remaining llama.cpp gap, and unchanged parity/MTP limitations.

### Task 4: Independent review and draft PR delivery

**Files:**
- Modify as needed: `docs/specs/2026-10-24-ds4-patch-series-design.md`
- Modify: `$E/performance/hc-bf16-decode/VALIDATION.md`
- Modify: draft PR #50 body/review evidence

**Interfaces:**
- Consumes: clean committed branch and complete evidence.
- Produces: reviewed pushed draft PR update.

- [ ] **Step 1: Run independent structural and correctness reviews**

Use the thermo-nuclear-code-quality-review skill for structure and a separate correctness/tests reviewer. Fix Critical/Important findings with RED→GREEN evidence; record Minor/deferred dispositions.

- [ ] **Step 2: Verify delivery state**

Run all required gates on final HEAD, reconstruct all patches, confirm clean worktrees and no GGUF/`libds4` holders, and record parent/scratch/llama.cpp commits and environment.

- [ ] **Step 3: Push and run the PR review loop**

Push `feat/qwen4-35b-ds4`, update the English PR body, and run fresh review rounds up to the cap. Post full reports and record all findings/dispositions and final validation. Keep PR #50 draft; do not merge or mark ready.
