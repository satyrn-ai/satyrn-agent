# Qwen4 Q6_K Dense Prefetch Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Beat pinned llama.cpp robustly by overlapping two Q6_K dense superblock loads without changing arithmetic or generic dispatch.

**Architecture:** Add a separate PF2 kernel beside the current two-simdgroup/two-row Q6_K dense kernel. A Qwen4-specific host wrapper selects PF1/PF2 for up to three decode rows, while generic and other-model callers remain PF1. Numerical equality and paired production wins govern promotion.

**Tech Stack:** C99, Objective-C Metal host dispatch, Metal shaders, Python 3 evidence scripts, devenv + uv.

**Spec:** `docs/specs/2026-12-05-qwen4-35b-m4-q6k-dense-prefetch-design.md`

## Global Constraints

- Work only in `.worktrees/qwen4-35b-ds4`; do not modify the main checkout or llama.cpp. Keep the stock GGUF unchanged.
- `E=/Users/koudai/work/satyrn-handoff/evidence/qwen4-35b`; fixed IDs are `$E/parity/chat-logits/teacher-forced-ids.txt` and the source is `$E/ds4_prompt_logits.c`.
- Before every build/model run require empty `lsof | grep -E '\.gguf|libds4'`; run one model process with `timeout -k 10`.
- Use TDD and canonical devenv + uv. Initial wrapper default is off; explicit zero restores generic PF1.
- Admission is nonzero dimensions, `in_dim % 256 == 0`, and T=1/2/3. The no-override default is restricted to the stock 35B Q6_K shape set `(2048,8192),(2048,4096),(2048,512),(2048,248320)`. Explicit enable permits other aligned shapes for oracle/ragged tests, while other Qwen4-family models never take the promoted default. Verify mode, backends, and other models retain current paths.
- Require independent double references, PF1-generic bitwise outputs/guards, fixed token IDs, all 248,320 logits byte-identical, argmax 4105, KL 0, and max difference 0.
- Promotion requires at least 1% median improvement and 6/7 wins at both contexts in seven fresh-process ABBA pairs. This implies roughly 7–11% improvement on the target kernel, with the larger relative win needed at 8192; do not re-litigate a miss after measurement.
- Keep documents/evidence/commits/PR text English. Keep PR #50 draft.

## Review Focus

- PF2 can accidentally change the part/sum order: Task 1 compares every output byte against generic PF1 and independent doubles.
- A ragged final row can read or write beyond the weight/output allocation: Task 1 pads weight reads and guards every token window.
- A wrapper can capture Q6_K verify/prefill calls unintentionally: Task 1 rejects T=4 and leaves the verify bypass intact.
- An ignored PF environment can produce false GREEN: Task 2 requires actual kernel names, grid, and tpt.
- Output-head timing can hide a small-grid regression: Task 2 records per-grid deltas and production pair deltas without dropping outliers.

**Status:** Completed as a rejected performance experiment. All numerical tests and full-model logits passed, but PF2 lost at both contexts. The implementation commits were discarded before push; the delivered series remains at 53 patches.

---

### Task 1: PF2 kernel, Qwen4 wrapper, and exact tests

**Files:**
- Modify: `.ds4/tree/metal/qwen4.metal`
- Modify: `.ds4/tree/ds4_gpu.h`
- Modify: `.ds4/tree/ds4_metal.m`
- Modify: `.ds4/tree/ds4.c`
- Modify: `.ds4/tree/tests/test_qwen4_kernels.c`
- Modify: `docs/specs/2026-10-24-ds4-patch-series-design.md`
- Create: `$E/performance/q6k-dense-prefetch/test_non_apple_fallback.c`
- Export: next free patch number at export time

**Interfaces:**
- Consumes: current `kernel_qwen35_q6_K_matmul_f32`, `arena_q6_K`, `qwen35_mv_ref`, `ds4_gpu_matmul_q6_K_tensor()`, and the Q6_K arm in `qwen4_gemv_rows()`.
- Produces:
  - `kernel_qwen35_q6_K_matmul_f32_pf2`
  - `uint32_t ds4_gpu_qwen4_q6k_dense_pf(void)`
  - `int ds4_gpu_qwen4_q6k_dense_enabled(uint32_t in_dim, uint32_t out_dim, uint32_t n_tokens)`
  - `int ds4_gpu_qwen4_q6k_dense_gemv_tensor(...)` with the exact signature in the spec
  - `DS4_QWEN4_Q6K_DENSE=0|1`, initially default 0
  - `DS4_QWEN4_Q6K_DENSE_PF=1|2`, initially PF2 when enabled

- [ ] **Step 1: Write the failing isolated test**

Add Apple-gated `test_qwen4_q6k_dense_pf(a,T,in_dim,out_dim)` and `DS4_TEST_QWEN4_Q6K_DENSE_ONLY`. Cover T=1/2/3, `(2048,2048),(2048,4096)`, and ragged `(768,257)` so PF2 pairs coincide with a partial final row. Use independent `arena_q6_K` shadows and `qwen35_mv_ref`; baseline is `ds4_gpu_matmul_q6_K_tensor`. Fill every output token and 16 trailing guards, pad ragged weights through the last read row, and compare PF1/PF2 byte-exactly to generic. Assert the PF accessor, invalid PF snapping, explicit enable/disable, T=4 and non-256 rejection, default rejection of non-stock `in_dim=2560`, and non-Apple fallback. Register all arms in the default suite.

Run from `.ds4/tree`; expected link failure for missing wrapper/accessor:

```bash
devenv shell -- make -C . tests/test_qwen4_kernels
DS4_TEST_QWEN4_Q6K_DENSE_ONLY=1 ./tests/test_qwen4_kernels
```

- [ ] **Step 2: Implement PF2 without changing baseline code generation**

Copy the current one-block body into a separate PF2 kernel. For each lane-owned pair, preload both blocks' weights/activations, then replay the original `part[0..3]` and `sums[r]` operations in the same order. Handle an odd final block with the original body. Do not modify the existing PF1 kernel.

- [ ] **Step 3: Implement host wrapper and graph selection**

Append the enum/name, validate all buffers/model ranges, and snap invalid PF to 2. The no-override predicate accepts only the stock shape set; explicit enable permits aligned experimental shapes. In the Q6_K arm of `qwen4_gemv_rows()`, assign the wrapper result to `rc` and break when enabled, preserving the existing tensor-named failure diagnostic without computing twice. Verify mode keeps its existing bypass. Non-Apple wrapper/enabled fallbacks return zero; the PF accessor stub returns 2.

- [ ] **Step 4: Verify, export, and commit**

Run isolated tests, `-U__APPLE__ -Werror` fallback, `devenv shell -- make -C .ds4/tree test-qwen4-kernels`, and build ds4-bench to compile graph wiring. Commit ds4, export patch 0054, update the ledger, and commit the parent.

### Task 2: Full-model equality and measured promotion decision

**Files:**
- Create: `$E/performance/q6k-dense-prefetch/compare_raw_logits.py`
- Create: `$E/performance/q6k-dense-prefetch/run_profiles.py`
- Create: `$E/performance/q6k-dense-prefetch/run_benchmark.py`
- Create: `$E/performance/q6k-dense-prefetch/summary.json`
- Export on promotion: next free patch number at export time

**Interfaces:**
- Consumes: Task 1 wrapper, PF accessor, and exact tests.
- Produces: numerical evidence and default decision.

- [ ] **Step 1: Prove full-model equality**

Run generic and PF2 `ds4_prompt_logits` on the fixed IDs. Require all 248,320 logits byte-identical, identical token IDs, argmax 4105, KL 0, and maximum difference 0 before performance work.

- [ ] **Step 2: Profile actual PF1/PF2 dispatches**

Capture ten-step timelines three times per arm at 2048 and 8192. The positional substring `kernel_qwen35_q6_K_matmul_f32` also matches `_pf2`. Require the PF2 kernel name, `tpt=64x1x1`, and expected grids `62080x1x1` (output head), `2048x1x1` (lin_qkv/attn_q), `1024x1x1` (lin_gate), and `128x1x1` (attn_v). Require zero unknown time and reconciliation below 0.02%. Record total and per-grid medians, including every regressed grid.

- [ ] **Step 3: Run seven production ABBA pairs per context**

Use fresh processes, alternating order, 128 decode tokens, no timeline/timing/flush environment, and `gen_steady_tps`. Save every command/environment/CSV/log and pair delta. Do not drop outliers.

- [ ] **Step 4: Apply the decision test-first**

If both contexts pass 1% and 6/7, add the no-override M4-Max assertion, watch RED, change only the wrapper default, and run GREEN. Preserve explicit rollback and PF overrides. Export patch 0055. Otherwise leave the wrapper off and create no promotion patch.

### Task 3: Final comparison, quality, review, and draft delivery

**Files:**
- Create: `$E/performance/q6k-dense-prefetch/VALIDATION.md`
- Modify: `docs/specs/2026-12-04-qwen4-35b-ds4-design.md`
- Modify: draft PR #50 body/review evidence

**Interfaces:**
- Consumes: Task 2 result and the approved backend-aware parity policy.
- Produces: reviewed, reconstructed draft evidence.

- [ ] **Step 1: Repeat final-default equality and cross-engine comparison**

At the actual final PF default, repeat full logits. Run three fresh defaults and seven interleaved llama.cpp pairs per context; claim robust 2048 superiority only from pair distributions.

- [ ] **Step 2: Run all verification and quality gates**

Run full static, 50 shell tests, 290 model-free tests with 100% coverage, reconstructed native suites, non-Apple fallback, and ds4-eval/regrade. Update the main spec without marking legacy exact traces passed.

- [ ] **Step 3: Reconstruct and document**

Run `tools/ds4-check.sh --model qwen35`; write VALIDATION.md with revisions, tests, profiles, ABBA raw data, default decision, llama.cpp distributions, quality, and external-MTP/coverage limits.

- [ ] **Step 4: Review and publish the draft**

Run fresh structural/correctness reviews and the bounded PR review loop. Fix evidenced Critical/Important findings with RED→GREEN tests, push, post full reports, record dispositions, and keep PR #50 draft.
