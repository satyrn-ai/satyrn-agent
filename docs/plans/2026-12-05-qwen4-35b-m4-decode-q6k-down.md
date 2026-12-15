# Qwen4-35B M4 Q6_K Routed-Down Decode Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reduce ordinary Qwen4 decode time by replacing only the Q6_K routed/shared down-row dot with the proven two-row Q6_K matvec algorithm, then promote it on M4 Max only if numerical and seven-pair throughput gates pass.

**Architecture:** Keep `ds4_gpu_qwen4_moe_down_tensor()` and all graph/layout code unchanged. Add one specialized Metal kernel behind `DS4_QWEN4_Q6K_DOWN`, initially opt-in, with the generic kernel always available for A/B and rollback.

**Tech Stack:** C99, Objective-C Metal host dispatch, Metal Shading Language, native C tests, Python evidence tools, `ds4-bench`, `ds4-eval`, ds4 patch tooling.

**Spec:** `docs/specs/2026-12-05-qwen4-35b-m4-decode-hotspot-design.md` (Selected hotspot addendum)

## Global Constraints

- Worktree: `/Volumes/WD_Black_SN8100/work/satyrn-agent/.worktrees/qwen4-35b-ds4`; `$E` means `/Users/koudai/work/satyrn-handoff/evidence/qwen4-35b`; new evidence goes to `$E/performance/q6k-decode-down`.
- Stock GGUF only. Do not change prefill tiled MoE, Q4_K down, gate/up mid, output head, external MTP, CUDA/ROCm, NAX, or model mapping.
- Before every build/model run, save `lsof | grep -E '\.gguf|libds4'` and stop if nonempty. One model process at a time, `timeout -k 10`, never `--raw-prompt`.
- Initial default is the generic kernel. `DS4_QWEN4_Q6K_DOWN=0` is old and `=1` is candidate in one binary.
- Promote only after same-argmax/KL/max-delta gates and seven interleaved ABBA pairs pass at both 2048 and 8192. Default promotion is M4 Max-only and test-first.
- Export through `ds4-export`, reconstruct with `ds4-check --model qwen35`, preserve required trailers and update the ledger.
- English repository docs/evidence/commits/PR text; Japanese chat. Push/update draft PR #50 as already authorized; never merge or mark ready.

## Review Focus

- Shared expert type: Q6_K uses the new dot, Q8_0 falls back without reading routed selected IDs out of bounds.
- Ragged output rows and T tails: no out-of-bounds partial writes and all output sentinels survive.
- Numerical accumulation: independent double reference plus fixed autoregressive full logits, not only generic-kernel self-comparison.
- Device/override gate: initial default off; promoted default only M4 Max; explicit 0/1 still work.
- Performance attribution: production A/B excludes encoder timeline instrumentation; `gen_steady_tps` is authoritative.

---

### Task 1: Opt-in Q6_K routed/shared down kernel

**Files:**
- Modify: `.ds4/tree/metal/qwen4.metal` (new kernel after generic `kernel_qwen4_moe_down`)
- Modify: `.ds4/tree/ds4_metal.m` (enum/name, predicate, dispatch geometry)
- Modify: `.ds4/tree/ds4_gpu.h` (predicate declaration)
- Test: `.ds4/tree/tests/test_qwen4_kernels.c` (`test_q6k_down_rows`)
- Modify: `docs/specs/2026-10-24-ds4-patch-series-design.md`
- Export: `patches/qwen35/0036-qwen4-add-Q6-K-decode-down-kernel.patch`

**Interfaces:**
- Consumes: existing `ds4_gpu_qwen4_moe_down_tensor()` buffers, stock type 14 layout, `qwen4_row_dot()` fallback.
- Produces: `int ds4_gpu_qwen4_moe_down_q6k_enabled(void)` and `kernel_qwen4_moe_down_q6k`; same generic API/output layout, initial default off, explicit per-dispatch env override.

- [ ] **Step 1: Write the failing focused tests**

Add `test_q6k_down_rows(arena_t *a, uint32_t out_dim, uint32_t T, uint32_t shared_type)` with NE=8, slots=6, F=512, and 16 output guards. Generate Q6_K routed weights and Q6_K or Q8_0 shared weights plus random mid/selected inputs. Compute every routed/shared partial in double from independently dequantized values. Call the existing generic API with env=0 and env=1; require both outputs and guards to pass `check_tensor(..., 2e-5)`, and check F+1 rejection. Assert the new predicate is false with env=0 and true with env=1 on M4 Max. Invoke stock `(2048,1,14)`, `(2048,2,8)`, `(2048,9,14)`, and ragged `(1027,2,14)` cases. Keep existing `test_moe_types` Q6_K integration cases.

- [ ] **Step 2: Verify RED**

After a holder check, run:

```bash
DS4_TEST_TMPDIR="$E/tmp" devenv shell -- make -C .ds4/tree test-qwen4-kernels
```

Expected: compile failure for the missing `ds4_gpu_qwen4_moe_down_q6k_enabled` declaration. Save `tests-red.log`.

- [ ] **Step 3: Implement the minimal kernel and dispatch**

Declare the predicate under `#ifdef __APPLE__`, with a non-Apple
`static inline ... { return 0; }` fallback in `ds4_gpu.h`; keep
`test_q6k_down_rows` and its call site Apple-gated so `test-qwen4-cuda` still
links. The Metal predicate is initially
`override >= 0 ? override != 0 : 0`. Append `QWEN4_K_MOE_DOWN_Q6K` and `kernel_qwen4_moe_down_q6k` after the BF16 combine-norm entries. Preserve the generic four-simdgroup/two-row geometry, lane map, and accumulation order. For each lane derive group, n128, quarter, ql/qh bases and shifts once; for each superblock load `d` and `scale` once, decode eight packed values directly, and use an explicit float `value` plus `fma(value, y, acc)` to preserve generic bitwise outputs without per-weight helper calls or repeated index divisions. Route each `(token,slot)` with `db + ebase` and preserve the partial layout. Use the same Q6_K loop for a type-14 shared slot and `qwen4_row_dot()` with `db + ebase` for another shared type. Guard row0, slot, token, and ragged rows.

For routed type 14 with `ff_dim%256==0` and the predicate true, dispatch the new kernel with the unchanged generic grid/threadgroup geometry; otherwise retain the existing kernel. Do not add function constants or change bindings. Export patch 0036 and update the ledger count/range/row.

- [ ] **Step 4: Verify focused and reconstructed GREEN**

Run the focused test, export, reconstruct, and run model/host/n-gram/kernel/frontend/session-state suites. Save `tests-green.log` and reconstructed logs. Existing generic-path tests must remain green with the variable unset and =0.

- [ ] **Step 5: Commit the engine and patch**

Scratch subject: `qwen4: add Q6_K decode down kernel`, with all required trailers. Parent subject: `perf(ds4): add Qwen4 Q6_K decode down kernel`.

### Task 2: Fixed-position numerical gate and production A/B

**Files:**
- Create: `$E/performance/q6k-decode-down/logit-comparison.json`
- Create: `$E/performance/q6k-decode-down/benchmark.csv`
- Create: `$E/performance/q6k-decode-down/summary.json`
- Create: `$E/performance/q6k-decode-down/run_benchmark.py`

**Interfaces:**
- Consumes: Task 1 same-binary env=0/1 dispatch and existing teacher-forced ids/compare tools.
- Produces: full-logit acceptance evidence and paired production throughput measurements without encoder timeline instrumentation.

- [ ] **Step 1: Capture ordinary autoregressive logits**

Build `$O/ds4_prompt_logits` from `$E/ds4_prompt_logits.c` and the current engine objects, using the same Metal frameworks as `ds4-bench`. From `.ds4/tree`, run env=0 and env=1 separately with the stock model and `$E/parity/chat-logits/teacher-forced-ids.txt`, writing `$O/off-tokens.json/off-logits.f32` and `$O/on-tokens.json/on-logits.f32`. Require identical input/output token IDs, argmax 4105 for both, old→new KL <= `0.0000416593`, and max absolute difference <= `0.607279`. Save the comparison and stop on failure.

- [ ] **Step 2: Implement the paired benchmark driver**

`run_benchmark.py` takes binary/model/prompt/context/output paths and seven pairs. Pair order follows ABBA (`0,1`, `1,0`, `1,0`, `0,1`, `0,1`, `1,0`, `1,0`); each arm is a fresh `ds4-bench` process with 128 generated tokens and no timeline/timing variables. Check holders before every process, save each CSV/log, parse `gen_steady_tps` and `gen_tps`, and write all raw rows plus per-context medians, pair wins, and promotion booleans.

- [ ] **Step 3: Run both contexts**

Run seven pairs at 2048 and seven at 8192, not concurrently. Promotion requires at least 5% median candidate improvement and at least 6/7 pair wins at each context. Record raw values even if the gate fails; do not repeat selectively to obtain a desired result.

- [ ] **Step 4: Reprofile the candidate**

Capture one 50-step encoder timeline for each arm at 2048 using the validated decode-hotspot analyzer, adding `kernel_qwen4_moe_down_q6k` to the positional map. Confirm the Q6_K down encoder is replaced and report its before/after GPU time separately from production tok/s.

### Task 3: Default decision, quality, and full verification

**Files:**
- Modify only on promotion: `.ds4/tree/ds4_metal.m`, `.ds4/tree/tests/test_qwen4_kernels.c`, `.ds4/tree/ds4_gpu.h`
- Create: `$E/performance/q6k-decode-down/VALIDATION.md`
- Export on promotion: `patches/qwen35/0037-qwen4-default-Q6-K-down-on-M4-Max.patch`

**Interfaces:**
- Consumes: Task 2 objective gates.
- Produces: M4 Max-only default if earned, otherwise a documented opt-in experiment; complete native/portable/quality evidence.

- [ ] **Step 1: Apply the default decision test-first**

If and only if Task 2 passes, add Apple-guarded
`ds4_gpu_device_is_m4_max()` with a non-Apple inline zero fallback. Change the
no-override predicate test to require
`ds4_gpu_qwen4_moe_down_q6k_enabled() == ds4_gpu_device_is_m4_max()`, watch it
fail on M4 Max, then change the no-override predicate to that device predicate.
Explicit 0/1 assertions remain device-independent and must still pass. Export patch 0037 and update the ledger. If the gate fails, keep default off and do not create 0037.

- [ ] **Step 2: Run full verification**

Run the focused and reconstructed native suites, full static gate, portable
shell suite, model-free Python with 100% coverage, and
`tools/ds4-cuda.sh make -C .ds4/tree test-qwen4-cuda` to verify the header's
non-Apple fallback. Run `ds4-check --model qwen35` after every export. Preserve all logs.

- [ ] **Step 3: Refresh quality and final default speed**

Run `ds4-eval -m MODEL --suite hard-smoke --trace $O/eval-hard-smoke.trace`, then regrade that trace; record passed/failed/incomplete/unknown/parse-error counts. Benchmark the final default at 2048/8192 and compare with the pinned llama.cpp results without claiming chat parity. Leave the original 64-token parity failures explicit.

- [ ] **Step 4: Write the validation report**

Include profile motivation, kernel algorithm, independent test coverage, logits, all seven-pair raw/medians, pair-win counts, final default decision, quality counts, remaining llama.cpp gap, and non-goals. Do not call the work production-ready.

### Task 4: Independent review and draft PR delivery

**Files:**
- Modify: `docs/specs/2026-10-24-ds4-patch-series-design.md` as needed
- Modify: `$E/performance/q6k-decode-down/VALIDATION.md`
- Modify: draft PR #50 body/review evidence

**Interfaces:**
- Consumes: clean committed branch and complete Task 3 evidence.
- Produces: reviewed, pushed draft PR update with exact commits and limitations.

- [ ] **Step 1: Run fresh structural and correctness reviews**

Give one reviewer the `thermo-nuclear-code-quality-review` skill for structure/maintainability and another correctness/tests. Review the complete new diff plus profile/parser changes. Fix Critical/Important findings with RED→GREEN tests; record Minor/deferred dispositions.

- [ ] **Step 2: Verify delivery state**

Run all required gates on final HEAD, reconstruct every patch, confirm a clean worktree and no GGUF/`libds4` holders, and record parent/scratch/llama.cpp commits and environment.

- [ ] **Step 3: Push and rerun the PR review loop**

Push `feat/qwen4-35b-ds4`, update the English PR body with Q6_K decode results and limitations, and run the PR review loop with fresh reviewers up to its cap. Post full reports and record every finding/disposition and validation command. Keep PR #50 draft; do not merge or mark ready.
