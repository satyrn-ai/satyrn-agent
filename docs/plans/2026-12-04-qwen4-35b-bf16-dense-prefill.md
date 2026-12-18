# Qwen4-35B BF16 Dense Prefill Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Move stock BF16 dense projections to ds4's tiled Metal dense GEMM, measure the remaining llama.cpp gap, and publish throughput plus `ds4-eval` quality evidence in the existing draft PR.

**Architecture:** Add BF16 to the current dense-mm host/shader input paths and select it only for prefill-sized batches in `qwen4_gemv_rows`. Keep the existing row kernels for decode and small batches, and reuse the current k-split scratch/reduction implementation.

**Tech Stack:** C99, Metal Shading Language, native C tests, ds4 patch tooling, `ds4-bench`, `ds4-eval`, llama.cpp reference tools, GitHub CLI.

**Spec:** `docs/specs/2026-12-04-qwen4-35b-bf16-dense-prefill-design.md`

## Global Constraints

- `$E` means `$HOME/work/satyrn-handoff/evidence/qwen4-35b`; new artifacts go under `$E/performance/bf16-dense`.
- Use the unmodified stock Qwen4-35B-A3B Q4_K_M GGUF. No repack, conversion, or Q8 change.
- Do not change decode/MTP behavior, CUDA/ROCm, NAX/raw16, GDN/QSA, or multi-GPU code in this task.
- Preserve F32/F16/Q8_0 dispatch and Qwen3.8 behavior. Enable BF16 dense-mm only for `n_tok > 64` with `!DS4_QWEN4_DENSE_MM_LEGACY`, so every decode batch up to the native 64-row cap keeps its current path.
- The original exact 64-token parity failure remains disclosed; do not claim production readiness.
- Before every build/model run, check `lsof | grep -E '\.gguf|libds4'`; use one model process at a time and `timeout -k 10` for model runs.
- Export through `ds4-export`, verify `ds4-check --model qwen35`, and include all required patch trailers.
- All repository docs, evidence, commits, and PR text must be English.
- The existing draft PR #50 is authorized for updates and pushes. Keep it draft and rerun its review loop after the new commits.

## Review Focus

- BF16 sign/exponent/mantissa handling: compare every staged value against an independent double reference.
- Ragged dimensions and k-split reduction: retain odd output rows, partial tiles, and sentinel checks.
- Small/decode batches: prove `n_tok <= 64` stays on existing row paths, including native session batching.
- Numerical drift: use a 128-token prefill so the tiled MoE path and BF16 dense path both execute.
- Quality regression: report `ds4-eval` pass/fail/incomplete results separately from speed.

---

### Task 1: BF16 dense-mm support and dispatch

**Files:**
- Modify: `.ds4/tree/ds4_metal.m` (`ds4_gpu_qwen4_dense_mm_tensor`)
- Modify: `.ds4/tree/metal/qwen4.metal` (`qwen4_dm_stage8`)
- Modify: `.ds4/tree/ds4.c` (`qwen4_gemv_rows`)
- Test: `.ds4/tree/tests/test_qwen4_kernels.c` (`test_dense_mm` and BF16 A/B benchmarks)
- Modify: `docs/specs/2026-10-24-ds4-patch-series-design.md`
- Export: `patches/qwen35/0027-qwen4-add-BF16-dense-prefill-tiles.patch`

**Interfaces:**
- Consumes: `ds4_gpu_qwen4_dense_mm_tensor(out, x, map, size, offset, type, n_tokens, in_dim, out_rows)` and `arena_bf16`.
- Produces: type 30 accepted by dense-mm and selected by BF16 `qwen4_gemv_rows` for `n_tok > 64` when `(in_dim % 32) == 0` and the legacy switch is off.

- [ ] **Step 1: Add failing BF16 dense-mm tests**

Extend `test_dense_mm` so type 30 uses `arena_bf16` and the independent double reference. Add Apple-gated BF16 cases for T=33, 40, 65, 70, ragged rows, and k-split coverage. Add BF16 dense-mm-versus-multi-GEMV benchmark entries at T=256. Preserve the existing F32/F16/Q8_0 cases.

- [ ] **Step 2: Run the tests and record the expected failure**

Run:

```bash
DS4_TEST_TMPDIR="$E/tmp" devenv shell -- make -C .ds4/tree test-qwen4-kernels
```

Expected: `dense mm rejected type 30` followed by a failed BF16 assertion. Save `$E/performance/bf16-dense/tests-red.log`.

- [ ] **Step 3: Implement BF16 staging and prefill dispatch**

Accept type 30 in `ds4_gpu_qwen4_dense_mm_tensor`. In `qwen4_dm_stage8`, decode eight BF16 values to F32 with `uint16 << 16`. In `qwen4_gemv_rows`, add `!legacy && n_tok > 64 && (in_dim % 32) == 0` to the BF16 dense-mm branch, then fall back to the existing BF16 multi-GEMV path when dense-mm rejects or is unsuitable. The `>64` boundary preserves native session batching and every other decode path.

- [ ] **Step 4: Run focused and reconstructed tests**

Run the focused kernel test and the BF16 T=256 A/B benchmark, then export and run:

```bash
devenv shell -- uv run --frozen bash tools/ds4-check.sh --model qwen35
DS4_TEST_TMPDIR="$E/tmp" devenv shell -- make -C .ds4/check/qwen35 \
  test-qwen4-model test-qwen35-host test-qwen4-ngrams test-qwen4-kernels test-frontends
```

Save all logs and update the patch-series ledger.

- [ ] **Step 5: Commit the engine and patch**

Use scratch subject `qwen4: add BF16 dense prefill tiles` and parent subject `perf(ds4): add Qwen4 BF16 dense prefill tiles`. Include `Upstream`, `Retire-when`, and `Carried-commits` in the scratch commit and update the patch-series ledger.

### Task 2: Numerical, throughput, and quality validation

**Files:**
- Create: `$E/performance/bf16-dense/logit-comparison.json`
- Create: `$E/performance/bf16-dense/benchmark.csv`
- Create: `$E/performance/bf16-dense/summary.json`
- Create: `$E/performance/bf16-dense/eval-hard-smoke.trace`
- Create: `$E/performance/bf16-dense/VALIDATION.md`

**Interfaces:**
- Consumes: Task 1 engine, previous Q6_K benchmark artifacts, and the 128-token evidence tools.
- Produces: numerical, performance, and quality evidence suitable for the PR body.

- [ ] **Step 1: Compare 128-token raw logits**

Capture before/after ds4 logits and llama.cpp logits for the same 128-token prefill. Record argmax, KL, largest absolute difference, and top candidates. Require the same argmax, before→after KL no greater than the Q6_K comparison's 0.0000689040, and maximum absolute difference no greater than its 1.68462. Otherwise stop and isolate the regression before updating the PR. Include the previous Q6_K values for provenance and do not claim bitwise preservation.

- [ ] **Step 2: Benchmark BF16 dense prefill**

Run three fresh ds4 Qwen4 processes at 2048 and 8192 tokens with 128 decode tokens. In the same session, refresh the immediately preceding Q6_K and llama.cpp arms. Record every run and medians, with commit, macOS version, and date for every arm. Compare against Qwen3.8 ds4, llama.cpp Qwen4, ds4 before Q6_K tiling, ds4 with Q6_K tiling, and ds4 with Q6_K+BF16 tiling.

- [ ] **Step 3: Run the initial quality evaluation**

Build `ds4-eval` and pre-flight with `./ds4-eval --validate-cases` followed by one hard-smoke case. Then run all 12 cases with `--plain --trace "$E/performance/bf16-dense/eval-hard-smoke.trace"` under `timeout -k 10 7200`. Do not retry incomplete cases on the initial run; any `--retry-incomplete` run must be separately labeled. Record passed/failed/incomplete counts and regrade the trace. Preserve logs and environment hashes. Do not treat this curated suite as an official leaderboard result.

- [ ] **Step 4: Run the complete verification gates**

Run the full static gate, 50 shell tests, 290 model-free Python tests with 100% coverage, and reconstructed native/frontend suites.

- [ ] **Step 5: Write the English validation summary**

Include throughput changes, remaining llama.cpp gap, numerical deltas, `ds4-eval` results, original parity failure, and remaining GDN/QSA/decode/MTP work.

### Task 3: Update the existing draft PR

**Files:**
- Create: `$E/performance/bf16-dense/pr-body.md`
- Modify: PR #50 description and review evidence

**Interfaces:**
- Consumes: a clean committed branch and complete Task 2 evidence.
- Produces: an updated English draft PR with a fresh review-evidence run.

- [ ] **Step 1: Run final independent reviews**

Include structural/maintainability and correctness/tests reviewers on the complete diff. Fix P0 findings and worthwhile P1 findings; record all other dispositions.

- [ ] **Step 2: Verify delivery state**

Confirm a clean worktree, reconstruct all patches, pass all gates, and leave no GGUF/libds4 holders. Record exact final commit IDs.

- [ ] **Step 3: Update the English PR body**

Add BF16 implementation details, five-arm benchmark comparison, numerical deltas, and `ds4-eval` results. Preserve the original Q6_K results and parity caveats.

- [ ] **Step 4: Push and rerun the PR review loop**

Push the branch, run the review loop on PR #50 with a fresh reviewer, record every finding and validation result in the PR description, and keep it draft. Do not merge or mark ready.
