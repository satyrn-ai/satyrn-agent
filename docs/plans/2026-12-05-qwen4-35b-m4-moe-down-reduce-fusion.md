# Qwen4 MoE Down+Reduce Fusion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove Qwen4 decode partial-output and reduce overhead while preserving every dot, reduction, and HC update bit for bit.

**Architecture:** Add two row-parallel fused kernels that reuse the validated Q4_K/Q6_K routed-down helpers and generic shared row dot. Extract the existing Q6_K down body into a shared inline helper without changing its arithmetic. One simdgroup owns one output row and walks routed slots then shared slot in reduce order. Lane zero stores the final output and accumulates `R[s][d] += wgt[s]*acc` for four streams; no atomics, partial writes, or separate reduce dispatch occur in the fused path.

**Tech Stack:** C99, Objective-C Metal host dispatch, Metal shaders, Python 3 benchmark/evidence scripts, devenv + uv.

**Spec:** `docs/specs/2026-12-05-qwen4-35b-m4-moe-down-reduce-fusion-design.md`

## Global Constraints

- Work in `.worktrees/qwen4-35b-ds4`; do not modify the main checkout or llama.cpp reference checkout. Keep the stock GGUF unchanged.
- `E=/Users/koudai/work/satyrn-handoff/evidence/qwen4-35b`; fixed IDs are `$E/parity/chat-logits/teacher-forced-ids.txt` and the logits source is `$E/ds4_prompt_logits.c`.
- Before every build/model run, require empty `lsof | grep -E '\.gguf|libds4'`; use one model process and `timeout -k 10` for model execution.
- Use canonical devenv + uv and TDD. Initial fusion default is off; explicit zero restores the current separate Q4_K/Q6_K down and reduce path.
- Admission is routed Q4_K/Q6_K, `in_dim=512`, `out_dim=2048`, T=1/2/3, eight routed slots, one shared slot, and four HC streams. Other shapes/backends remain unchanged.
- Require generic/current-bitwise outputs and R, fixed token IDs, all 248,320 logits byte-identical, argmax 4105, KL 0, and maximum difference 0.
- Promotion requires at least 1% median improvement and 6/7 wins at both contexts in seven fresh-process ABBA pairs. Profiling is not a substitute.
- Keep documents/evidence/commits/PR text in English. Update draft PR #50 only; never merge or mark ready.

## Review Focus

- Slot order or shared-gate ordering can change rounding: Task 1 compares the entire output and R against the current separate path.
- Multiple lanes can accidentally perform the same R store: Task 1 catches this with initial R values and exact guards.
- An enabled-but-failed fused dispatch must not fall through and execute down twice: Task 1 makes fused selection a direct return with host failure coverage.
- Kernel names alone cannot prove removed dispatches: Task 2 validates per-layer record sequences and total down+reduce time.
- A faster fused profile can lose production from reduced parallelism: Task 2 makes the seven-pair production gate authoritative.

**Status:** Completed as a rejected performance experiment. Independent and current-path bitwise tests plus full-model logits passed. Fused NSG=4 took 2054.17 µs versus 1698.94 µs for separate down+reduce at 2048; NSG=8/16 were also slower. The implementation commits were discarded before push and the delivered series remains at 53 patches.

---

### Task 1: Fused Q4_K/Q6_K kernels and exact host admission

**Files:**
- Modify: `.ds4/tree/metal/qwen4.metal`
- Modify: `.ds4/tree/ds4_gpu.h`
- Modify: `.ds4/tree/ds4_metal.m`
- Modify: `.ds4/tree/ds4.c`
- Modify: `.ds4/tree/tests/test_qwen4_kernels.c`
- Create: `$E/performance/moe-down-reduce-fusion/test_non_apple_fallback.c`
- Modify: `docs/specs/2026-10-24-ds4-patch-series-design.md`
- Export: `patches/qwen35/0054-qwen4-add-MoE-down-reduce-fusion.patch`

**Interfaces:**
- Consumes: `qwen4_row_dot_q4k_word()`, `qwen4_row_dot_q6k()`, `qwen4_row_dot()`, `qwen4_hc_inject_weight()`, current `ds4_gpu_qwen4_moe_down_tensor()` and `ds4_gpu_qwen4_moe_reduce_tensor()`.
- Produces:
  - `kernel_qwen4_moe_down_reduce_q4k` and `kernel_qwen4_moe_down_reduce_q6k`
  - `int ds4_gpu_qwen4_moe_down_reduce_enabled(uint32_t weight_type, uint32_t in_dim, uint32_t out_dim, uint32_t n_tokens, uint32_t n_hc)`
  - `int ds4_gpu_qwen4_moe_down_reduce_tensor(...)` with the exact signature in the spec
  - `DS4_QWEN4_MOE_DOWN_REDUCE=0|1`, initially default 0
  - `DS4_TEST_QWEN4_MOE_DOWN_REDUCE_ONLY` isolated test selection

- [ ] **Step 1: Add the failing isolated test**

Add an Apple-gated `test_moe_down_reduce_fused(a,T,routed_type,shared_type)`. Use stock 512-to-2048 shapes, T=1/2/3, routed Q4_K/Q6_K, and shared Q6_K/Q8_0/Q4_K fixtures supported by existing down tests. Compute every down dot, routed weight chain, sigmoid shared term, HC injection weight, and R accumulation with independent double loops. Set `DS4_QWEN4_Q4K_DOWN=1` and `DS4_QWEN4_Q6K_DOWN=1` explicitly for the current down+reduce byte-exact baseline, and additionally test the ambient default on M4 Max. Assert the fused candidate matches all output/R values and sentinels byte for byte, leaves partial storage unchanged, rejects wrong shapes/T=4/other routed types/n_hc!=4/slot-count/shared-less calls, and remains opt-in. Negative and `==n_total_expert` selections contribute `weight*0` without a down-row read; do not compare invalid selections against the current out-of-bounds down behavior. Register every arm in both the isolated block and default native suite.

Run from `.ds4/tree`:

```bash
devenv shell -- make -C . tests/test_qwen4_kernels
DS4_TEST_QWEN4_MOE_DOWN_REDUCE_ONLY=1 ./tests/test_qwen4_kernels
```

Expected: link failure for the missing fused host entry point.

- [ ] **Step 2: Implement the fused kernels**

Extract the Q6_K down row body byte-for-byte into `static inline float qwen4_row_dot_q6k(...)`; rerun `DS4_TEST_QWEN4_Q6K_DOWN_ONLY=1` to prove the extraction changes no bits. Use NSG=4 and grid `(ceil(out_dim/4),T)`. Compute the four HC weights once per threadgroup with the existing helper. For each routed slot in order, evaluate the routed helper, simd reduction, and `acc = acc + weight * sum` on every lane. Evaluate the shared generic dot last and add `sigmoid(shared_gate) * sum`. Only lane zero writes `out` and then accumulates R in stream order. Invalid routed indices contribute a zero dot without reading a down row. Keep the existing reduce expressions and default compiler FP semantics; do not blindly add `contract(off)` because the baseline has no pragma. The current-path byte gate is the authority if compiler code generation differs. Do not change the arithmetic of existing down/reduce kernels.

- [ ] **Step 3: Implement host dispatch and graph selection**

Append enum/name entries and bind both moe and reduce arguments. The public wrapper additionally rejects `n_slots!=8` and a missing shared slot, which the shape predicate alone cannot see. In `qwen4_graph_moe()`, after a successful mid and before separate down, directly return the fused result when enabled. Entry-point failure returns 0 and the graph returns that failure directly; the no-double-down property is verified by inspection and the Task 2 fused-arm run because the kernel test target does not link ds4.c. Add non-Apple inline zero fallbacks.

- [ ] **Step 4: Run exact tests, fallback, and full native suite**

Expected: independent double and current-path byte equality pass for every arm; non-Apple compile/run exits 0 with `-U__APPLE__ -Werror`; `make -C .ds4/tree test-qwen4-kernels` passes. Commit ds4, export patch 0054, update the patch ledger, and commit the parent.

### Task 2: Full-model equality, dispatch profiles, and promotion decision

**Files:**
- Create: `$E/performance/moe-down-reduce-fusion/compare_raw_logits.py`
- Create: `$E/performance/moe-down-reduce-fusion/run_profiles.py`
- Create: `$E/performance/moe-down-reduce-fusion/run_benchmark.py`
- Create: `$E/performance/moe-down-reduce-fusion/summary.json`
- Export on promotion: `patches/qwen35/0055-qwen4-default-MoE-down-reduce-on-M4-Max.patch`

**Interfaces:**
- Consumes: Task 1 fused entry point, environment switch, and exact tests.
- Produces: numerical evidence and the default-on/off decision.

- [ ] **Step 1: Prove fixed autoregressive equality**

Build the current `ds4_prompt_logits`. Run separate and fused arms on identical IDs. Require all 248,320 logits byte-identical, identical token IDs, argmax 4105, KL 0, and max difference 0 before performance work.

- [ ] **Step 2: Validate actual dispatch replacement and timing**

Capture ten-step timelines at 2048 and 8192 for separate/fused arms. Verify each fused layer has one down+reduce record in place of its previous down and reduce records, expected `tpt=128x1x1`, no unknown stages, and reconciliation below 0.02%. Record the fused total per layer. For attribution, report pre-fusion Q4_K down, Q6_K down, and reduce totals from the separate arm; a single fused encoder cannot provide an internal type/shared breakdown.

- [ ] **Step 3: Run production ABBA**

Run seven fresh-process interleaved pairs per context, 128 decode tokens, no timeline/timing/flush environment. Save all commands, environments, CSV/logs, `gen_steady_tps`, medians, and pair deltas. Keep outliers.

- [ ] **Step 4: Promote test-first only on success**

If both contexts pass 1% and 6/7, add the no-override `ds4_gpu_device_is_m4_max()` assertion, watch RED, change only the fused default, and rerun GREEN. Preserve explicit rollback and the separate down knobs. Export patch 0055. Otherwise leave fusion off and create no promotion patch.

### Task 3: Final evidence, review, and draft PR

**Files:**
- Create: `$E/performance/moe-down-reduce-fusion/VALIDATION.md`
- Modify: `docs/specs/2026-10-24-ds4-patch-series-design.md`
- Modify: `docs/specs/2026-12-04-qwen4-35b-ds4-design.md`
- Modify: draft PR #50 body/review evidence

**Interfaces:**
- Consumes: Task 2 decision and all prior Qwen4 evidence.
- Produces: a reconstructed, reviewed draft branch with explicit performance and correctness limits.

- [ ] **Step 1: Repeat final-default logits and llama.cpp comparison**

At the actual final default, repeat the full-logits byte gate. Run three fresh defaults and seven fresh interleaved llama.cpp pairs per context. Claim robust 2048 superiority only from the raw pair distribution.

- [ ] **Step 2: Run all gates and quality**

Run full static, 50 shell tests, 290 model-free tests with 100% coverage, reconstructed native suites, non-Apple fallback, and ds4-eval/regrade. Update the main spec to reference the approved backend-aware parity policy without marking legacy exact traces passed.

- [ ] **Step 3: Reconstruct and document**

Run `tools/ds4-check.sh --model qwen35` with every patch. Write VALIDATION.md with revisions, exact tests, profiles, raw ABBA, default decision, llama.cpp distributions, quality, and remaining external-MTP/coverage limits.

- [ ] **Step 4: Review and publish the draft**

Run fresh structural and correctness reviews and the bounded PR review loop. Fix evidenced Critical/Important findings with RED→GREEN tests. Push, post reports, record dispositions, and keep PR #50 draft.
