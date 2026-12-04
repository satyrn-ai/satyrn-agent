# Qwen4-35B M4 BF16 Decode Combine-Norm Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make BF16 HC combine-normalization available as an opt-in on M4 Max, prove exact kernel behavior, and publish numerical and decode-throughput evidence in PR #50.

**Architecture:** Add one BF16 instantiation to the existing combine-norm kernel and enable it with a dedicated device predicate so the unrelated Q8 pair remains unchanged. Preserve the separate HC path for prefill and other types.

**Tech Stack:** C99, Metal Shading Language, native C tests, ds4 patch tooling, `ds4-bench`, llama.cpp reference tools, GitHub CLI.

**Spec:** `docs/specs/2026-12-04-qwen4-35b-m4-decode-fusion-design.md`

## Global Constraints

- `$E` means `$HOME/work/satyrn-handoff/evidence/qwen4-35b`; new evidence goes under `$E/performance/decode-fusion`.
- Use the unmodified stock GGUF; no repack or quantization change.
- Do not change Q6_K linear pairing, prefill (`n_tok > 64`), external MTP, CUDA/ROCm, NAX, GDN/QSA, or multi-GPU behavior.
- Preserve F16/F32/Q8 behavior, alias rejection, output guards, the separate HC path for prefill, and the historical F16 default on M3 Ultra and CUDA.
- Before every build/model run, check `lsof | grep -E '\.gguf|libds4'`; run one model process at a time and use `timeout -k 10` for model runs.
- Export through `ds4-export`, verify `ds4-check --model qwen35`, and include all required trailers.
- All repository docs, evidence, commits, and PR text must be English.
- The user has explicitly authorized updating and pushing this branch and PR #50. Keep it draft while exact 64-token parity remains failed and rerun its review loop after new commits.

## Review Focus

- BF16 inject values and alias handling: exact F32 comparisons plus both rejection paths.
- Dedicated enable predicate: opt-in BF16 combine-norm without enabling the Q8 pair; Metal defaults off while historical F16 defaults on M3 Ultra and CUDA remain enabled.
- Decode-only state: prefill and external-MTP draft dispatch remain unchanged.
- Numerical acceptance: same argmax, KL ≤ 0.0000416593, max absolute delta ≤ 0.607279, otherwise stop and isolate.
- Performance claims: same-binary A/B plus medians of at least three fresh processes per context.

---

### Task 1: BF16 HC combine-normalization

**Files:**
- Modify: `.ds4/tree/ds4_metal.m` (pipeline registration, host wrapper, dedicated enable predicate)
- Modify: `.ds4/tree/metal/qwen4.metal` (BF16 instantiation)
- Modify: `.ds4/tree/ds4.c` (Metal graph admission)
- Modify: `.ds4/tree/ds4_qwen4_cuda.cuh` (delegate to the existing decode predicate)
- Modify: `.ds4/tree/ds4_rocm_unavailable.cu` (disabled stub)
- Modify: `.ds4/tree/ds4_gpu.h` (declaration and comments)
- Test: `.ds4/tree/tests/test_qwen4_kernels.c` (`test_decode_fusions`)
- Modify: `docs/specs/2026-10-24-ds4-patch-series-design.md`
- Export: `patches/qwen35/0030-qwen4-add-BF16-decode-combine-norm.patch`

**Interfaces:**
- Consumes: `qwen4_w_bf16`, `ds4_gpu_qwen4_hc_combine_norm_tensor`, and the existing exact fusion test.
- Produces: BF16 `kernel_qwen4_hc_combine_norm_bf16` and `ds4_gpu_qwen4_hc_combine_norm_enabled()`, with separate output/injection buffers, alias rejection, and no Q8-pair change. CUDA delegates to its existing predicate and the ROCm stub returns 0, preserving behavior and satisfying linking.

- [ ] **Step 1: Add the failing BF16 combine-norm case**

Parameterize the exact combine-norm test over F16 and BF16. Use `arena_f16` for type 1 and `arena_bf16` for type 30, keeping exact output/guard comparisons and both alias rejections. Assert the enable predicate is false with `DS4_QWEN4_HC_COMBINE_NORM=0` and true with `=1`.

- [ ] **Step 2: Run the focused test and preserve the failure**

Run:

```bash
DS4_TEST_TMPDIR="$E/tmp" devenv shell -- make -C .ds4/tree test-qwen4-kernels
```

Expected: BF16 combine-norm dispatch rejection while the F16 cases pass. Save `$E/performance/decode-fusion/tests-red.log`.

- [ ] **Step 3: Implement BF16 combine-norm and dedicated enablement**

Add the BF16 instantiation and append its pipeline enum/name at the end of both lists. Accept type 30 in the host wrapper and select the new pipeline. Add `ds4_gpu_qwen4_hc_combine_norm_enabled()` with `DS4_QWEN4_HC_COMBINE_NORM` override. Keep the default disabled after the measured M4 Max median regression; every device remains opt-in. Add a CUDA predicate that delegates to `ds4_gpu_qwen4_decode_fusions_enabled()` and a ROCm stub returning 0 so existing behavior and links remain intact. Gate the graph's fused branch to Metal, `T == 1`, no active MTP predictor, and F16/BF16 inject types. Leave `ds4_gpu_qwen4_decode_fusions_enabled()` unchanged for the Q8 pair and update the M3 Ultra decode-default and single-token F16 header comments.

- [ ] **Step 4: Run focused and reconstructed tests**

Run the focused test, export, then run:

```bash
devenv shell -- uv run --frozen bash tools/ds4-check.sh --model qwen35
DS4_TEST_TMPDIR="$E/tmp" devenv shell -- make -C .ds4/check/qwen35 \
  test-qwen4-model test-qwen35-host test-qwen4-ngrams test-qwen4-kernels test-frontends
```

Update the patch ledger through 0030, including its prose range and the opt-in default.

- [ ] **Step 5: Commit the engine and patch**

Use scratch subject `qwen4: add BF16 decode combine norm` and parent subject `perf(ds4): add Qwen4 BF16 decode combine norm`.

### Task 2: Decode numerical and performance validation

**Files:**
- Create: `$E/performance/decode-fusion/logit-comparison.json`
- Create: `$E/performance/decode-fusion/benchmark.csv`
- Create: `$E/performance/decode-fusion/summary.json`
- Create: `$E/performance/decode-fusion/VALIDATION.md`

**Interfaces:**
- Consumes: Task 1 engine and previous benchmark artifacts.
- Produces: exact-kernel evidence, ordinary decode-logit deltas, and same-binary plus cross-engine performance evidence.

- [ ] **Step 1: Compare ordinary decode logits**

Capture logits at identical positions before and after the fusion. Require the same argmax, before→after KL ≤ 0.0000416593, and maximum absolute difference ≤ 0.607279. Otherwise stop and isolate the regression. Confirm prefill and external-MTP dispatch are unchanged.

- [ ] **Step 2: Run same-binary A/B**

Using one binary, compare `DS4_QWEN4_HC_COMBINE_NORM=0` and `=1` at 2048 and 8192 tokens with 128 decode tokens. Record every run and medians. Confirm that the Q8 pair's enable predicate is unchanged and use the predicate assertions from Task 1 to prove the arms select different paths.

- [ ] **Step 3: Benchmark the final default**

Run at least three fresh processes per context with the opt-in build (`DS4_QWEN4_HC_COMBINE_NORM=1`) and the default build. Compare Qwen3.8 ds4, llama.cpp Qwen4, original ds4, Q6_K+BF16 prefill-optimized ds4, and decode-fused ds4. Use identical prompt files, the pinned llama.cpp build/flags, and record per-run values, medians, commit, macOS version, and date for every arm.

- [ ] **Step 4: Run full verification and hard-smoke**

Run the full static gate, 50 shell tests, 290 model-free Python tests with 100% coverage, and `ds4-eval` hard-smoke unconditionally. Record passed/failed/incomplete counts and regrade the trace.

- [ ] **Step 5: Write the English validation summary**

Include exact-kernel checks, decode-logit deltas, same-binary and final throughput, remaining decode gap, and excluded LM-head/MTP work.

### Task 3: Update PR #50

**Files:**
- Create: `$E/performance/decode-fusion/pr-body.md`
- Modify: PR #50 description and review evidence

**Interfaces:**
- Consumes: clean committed branch and complete Task 2 evidence.
- Produces: updated English draft PR with fresh review evidence.

- [ ] **Step 1: Run final independent reviews**

Review the complete diff with structural/maintainability and correctness/tests reviewers. Fix P0 findings and worthwhile P1 findings; record all other dispositions.

- [ ] **Step 2: Verify delivery state**

Confirm a clean worktree, reconstruct all patches, pass all gates, and leave no GGUF/libds4 holders. Record exact final commit IDs.

- [ ] **Step 3: Update the PR body**

Add BF16 combine-norm details, decode benchmark comparison, numerical results, and remaining LM-head/MTP work. Preserve the earlier Q6_K/BF16 prefill results and `ds4-eval` evidence.

- [ ] **Step 4: Push and rerun the PR review loop**

Push the branch, run the review loop on PR #50 with a fresh reviewer, record all findings and validation results, and keep it draft. Do not merge or mark ready.
