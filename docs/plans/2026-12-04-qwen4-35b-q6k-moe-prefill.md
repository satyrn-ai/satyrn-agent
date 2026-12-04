# Qwen4-35B Q6_K MoE Prefill Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Move stock Q6_K routed-down experts onto ds4's existing Metal tiled MoE path, validate their numerics, and publish before/after benchmark results in an English draft PR.

**Architecture:** Add Q6_K to the existing tiled-MoE graph and host-entry admission, then implement packed dequantization in the current simdgroup staging path. Reuse the current routing, tail, shared-expert, and output code; keep Q6_K out of the unvalidated tensor-op NAX path.

**Tech Stack:** C99, Metal Shading Language, native C tests, ds4 patch tooling, shell/Python verification, `ds4-bench`, llama.cpp reference benchmarks, GitHub CLI.

**Spec:** `docs/specs/2026-12-04-qwen4-35b-q6k-moe-prefill-design.md`

## Global Constraints

- `$E` means `$HOME/work/satyrn-handoff/evidence/qwen4-35b`.
- Use the unmodified stock Qwen4-35B-A3B Q4_K_M GGUF; no repack, Q8 conversion, or quantization change.
- Keep BF16 work, decode fusion, external MTP, CUDA/ROCm, and multi-GPU changes out of scope.
- Preserve the existing Q4_K tiled path, shared experts, list routing, tail handling, decode/MTP behavior, and CUDA dispatch selection.
- Keep Q6_K out of `qwen4_moe_mm_nax`; no raw16 or M5/NAX support claim is in scope.
- Exact 64-token llama.cpp parity is already failing; report new logit deltas and never claim this optimization fixes parity without passing those cases.
- Before every build or model process, check `lsof | grep -E '\.gguf|libds4'`; run one model process at a time and use `timeout -k 10` for model runs.
- Use canonical `devenv` + `uv` commands and run the complete required gates after implementation.
- Export through `ds4-export`, verify `ds4-check --model qwen35`, and include `Upstream`, `Retire-when`, and `Carried-commits` in the new patch.
- All repository documents, evidence, commit messages, benchmark summaries, and the draft PR description must be English.
- The user explicitly authorizes pushing this branch and opening a draft PR after implementation and verification. Do not mark it ready for review.

## Review Focus

- Every Q6_K group and sign/scale combination: compare tiled results with the independent reference in `test_moe_types` and `test_moe_mm_tiles_exact`.
- Ragged token/expert counts and tail buffers: retain the exact-tile tests' sentinel checks and NT/tail controls.
- Tensor-op variants: keep type 14 out of `qwen4_moe_mm_nax` so it always takes the validated simdgroup path; never take the MXFP4 `else` branch for type 14.
- Mixed stock layers: verify Q4_K-down layers keep their existing tiled results while Q6_K-down layers move off row kernels.
- Performance/correctness regression: compare raw logits and benchmark distributions rather than reporting a single best run.

---

### Task 1: Q6_K tiled MoE staging and admission

**Files:**
- Modify: `.ds4/tree/ds4.c` (`qwen4_expert_type_has_mm`)
- Modify: `.ds4/tree/ds4_metal.m` (mid/down Metal entry-point type allowlists)
- Modify: `.ds4/tree/metal/qwen4.metal` (`qwen4_mm_stage16`)
- Test: `.ds4/tree/tests/test_qwen4_kernels.c` (`test_moe_types`, `test_moe_mm_tiles_exact`)
- Export: `patches/qwen35/0024-qwen4-tile-q6_K-routed-down-prefill.patch`

**Interfaces:**
- Consumes: existing `ds4_gpu_qwen4_moe_mm_mid_tensor`, `ds4_gpu_qwen4_moe_mm_down_tensor`, packed `dequantize_q6_K_packed`, and the current raw16 structure.
- Produces: Q6_K (`type == 14`) staged as 16 half values per group for simdgroup tiles; `qwen4_expert_type_has_mm(14)` returns true only on Apple builds, and both Metal mid/down entry points accept type 14.

- [ ] **Step 1: Add the failing stock-shaped tiled tests**

In `test_moe_types`, remove the `dtype != 14u` exclusion so the existing Q4_K gate/up + Q6_K down cases exercise the tiled path at T=1, 2, 8, and 9. Add `test_moe_mm_tiles_exact(&arena, 14u)` beside the existing Q8_0 and MXFP4 exact-tile calls. For type 14, use a 768-wide down input (three Q6_K superblocks), enable the independent double-reference blocks, and add bounded error assertions rather than relying only on cross-cap byte equality. Keep NAX disabled for type 14 and preserve sentinel assertions.

- [ ] **Step 2: Run the focused tests and preserve the failures**

Run:

```bash
DS4_TEST_TMPDIR="$E/tmp" devenv shell -- make -C .ds4/tree test-qwen4-kernels
```

Expected: FAIL in the Q6_K tiled-down dispatch, initially including the Metal host-entry allowlist. Save the log under `$E/performance/q6k-moe/tests-red.log`.

- [ ] **Step 3: Implement packed Q6_K staging**

Add Q6_K to `qwen4_expert_type_has_mm()` on Apple builds only, preserving CUDA's current selection. Remove type 14 from both Metal mid/down rejection predicates in `ds4_metal.m`. In `qwen4_mm_stage16`, use `sb = b / 8`, advance the row by `sb * 210`, and compute `il = (b % 8) * 2 + (quarter0 >> 1)`. Port the packed word-load arithmetic from `dequantize_q6_K_packed`, writing `dst[4*i + j]` in its byte-lane order without per-value scalar row-dot calls. Leave `qwen4_moe_mm_nax` and raw16 unchanged; type 14 must never enter the MXFP4 fallback.

- [ ] **Step 4: Run focused and reconstructed native tests**

Run the focused kernel test, then export with `ds4-export` and run:

```bash
devenv shell -- uv run --frozen bash tools/ds4-check.sh --model qwen35
DS4_TEST_TMPDIR="$E/tmp" devenv shell -- make -C .ds4/check/qwen35 \
  test-qwen4-model test-qwen35-host test-qwen4-ngrams test-qwen4-kernels test-frontends
```

Expected: all tests PASS. Save logs under `$E/performance/q6k-moe/`.

- [ ] **Step 5: Commit the implementation and patch**

Commit the scratch engine change with the required patch trailers and subject `qwen4: tile Q6_K routed-down prefill`, export it, then commit the new patch in satyrn-agent with subject `perf(ds4): tile Qwen4 Q6_K routed-down prefill`.

### Task 2: Numerical and performance validation

**Files:**
- Create: `$E/performance/q6k-moe/logit-comparison.json`
- Create: `$E/performance/q6k-moe/benchmark.csv`
- Create: `$E/performance/q6k-moe/summary.json`
- Create: `$E/performance/q6k-moe/VALIDATION.md`

**Interfaces:**
- Consumes: Task 1 engine and the baseline evidence in `REPORT.md`, `performance/prefill-summary.json`, and `benchmarks/summary.json`.
- Produces: reproducible numerical and n=3 performance evidence for the PR description.

- [ ] **Step 1: Compare fixed-position raw logits**

Using the existing evidence-only llama.cpp and ds4 API tools, capture the `colors` position and the autoregressive divergence position with exact token IDs. Compare against the pre-change values in `parity/colors-logits/comparison.json` and `parity/chat-logits/autoregressive-comparison.json`. Record argmax, top candidates, KL, and largest absolute logit difference. Do not use `--raw-prompt` or claim the old parity failure is resolved unless the original three 64-token cases pass.

- [ ] **Step 2: Benchmark the optimized ds4 arm**

Run three fresh processes at 2048 and 8192 tokens with 128 decode tokens on the same prompt files as the baseline. Record each run and median prefill/steady-decode throughput. Use the baseline medians 175.01/173.98 prefill and 46.27/44.46 decode for the before/after comparison, recording the baseline commit, macOS version, and date beside them. If the improvement is within 10% of prediction, rebuild the pre-change tip for a fresh three-run baseline.

- [ ] **Step 3: Refresh the comparison arms**

On the same host and without changing the reference checkout, refresh three-run medians for llama.cpp Qwen4 and ds4 Qwen3.8-27B at 2048/8192 tokens. Produce one English table containing:

1. Qwen3.8-27B / ds4 baseline
2. Qwen4-35B-A3B / llama.cpp
3. Qwen4-35B-A3B / ds4 before optimization
4. Qwen4-35B-A3B / ds4 with Q6_K tiled MoE

- [ ] **Step 4: Run the complete verification gates**

Run the full static gate, 50 shell tests, 290 model-free Python tests with 100% coverage, and the reconstructed native/frontend suites. Save commands, exit codes, environment hashes, and all failures.

- [ ] **Step 5: Write the English validation summary**

Document measured improvements or regressions, numerical deltas, remaining parity failure, and explicitly unimplemented BF16/MTP/decode work. Commit the plan/spec and any repository documentation separately from mechanical patch regeneration.

### Task 3: Final review and English draft PR

**Files:**
- Create: `$E/performance/q6k-moe/pr-body.md`
- Modify: draft PR description for `feat/qwen4-35b-ds4`

**Interfaces:**
- Consumes: clean committed branch, complete Task 2 evidence, and final independent reviews.
- Produces: an English draft PR suitable for team discussion, not a ready-for-review approval claim.

- [ ] **Step 1: Run final independent reviews**

Run the repository-required review loop on the complete diff. Include one structural/maintainability reviewer and one correctness/tests reviewer. Fix P0 findings and worthwhile P1 findings, rerun affected verification, and record disposition of every finding.

- [ ] **Step 2: Verify delivery state**

Confirm the worktree is clean, all patches reconstruct, all required gates pass, no GGUF/libds4 holder remains, and the final report lists the exact commit IDs.

- [ ] **Step 3: Write the English PR body**

Include scope, implementation, tests, the four-arm benchmark table, numerical/parity caveats, non-goals, and links to evidence. State clearly that exact 64-token parity remains failed and external MTP is not included.

- [ ] **Step 4: Push and open the draft PR**

Push `feat/qwen4-35b-ds4` to `origin` and create a draft PR with an English title such as:

```text
Add stock Qwen4 35B Metal support and tile Q6_K MoE prefill
```

Use `gh pr create --draft --body-file "$E/performance/q6k-moe/pr-body.md"`. Record the PR URL in the final evidence summary. Do not mark the PR ready or merge it.
