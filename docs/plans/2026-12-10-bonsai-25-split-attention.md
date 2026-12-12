# Bonsai 2.5 Split-Key Attention Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make dense Bonsai 2.5 one- through eight-row attention faster than the pinned PrismML means by splitting DS4's grouped tensor-core tile over keys and merging its partials.

**Architecture:** Extend `attention_group` with contiguous split-key partial output, retain its existing arithmetic, and reuse `attn_merge`. A Qwen3.5-only dense entry opts into at most eight splits; generic Qwen dispatch remains unchanged. Trunk and built-in NextN calls share the same eight-row graph scratch.

**Tech Stack:** C11, CUDA C++, ds4 native patch workflow, CUPTI, compute-sanitizer, devenv, uv, pytest.

**Spec:** `docs/specs/2026-12-10-bonsai-25-split-attention-design.md`

## Global Constraints

- Native baseline is `8cf37412e47e16d94a0acc4c265f398db8373915`; use `sm_86` through `tools/ds4-cuda.sh`.
- Use at most eight contiguous splits: `splits=min(8, keys)` and `per=ceil(keys/splits)`.
- Preserve half-plus-residual Q/probability products and the existing partial layout and merge arithmetic.
- Do not change generic Qwen dispatch, FA dispatch, numerical tolerances, or performance limits.
- Complete grouped-plus-merge means must be at most **11.085 µs** at one row and **12.638 µs** at four rows, and below the failed unsplit means **13.468/13.438 µs**.
- If either strict standalone gate fails, stop, preserve evidence, revert the native experiment, and do not proceed to export.
- Do not claim issue 59 is complete unless fresh full-corpus medians reach **100.39 tok/s** off and **176.71 tok/s** with three drafts.

## Review Focus

- Empty trailing splits in short batches must contribute zero, not stale scratch or NaNs; Task 1's one-key and eight-row boundary cases pin this.
- Rows with different valid key counts must use their own causal limits; Task 1's mixed-row oracle pins this.
- Partial writes must stay inside the active split region and undersized scratch must be rejected before launch; Task 1's canary and bounds checks pin this.
- Forced fallback and generic Qwen calls must retain their old kernels and behavior; Tasks 1 and 2 pin this with oracle comparisons and CUPTI.
- Performance accounting must include exactly one merge for each multi-split grouped call; Task 2's split-aware parser fixture pins this.

---

### Task 1: Split-Key Grouped Tile, Qwen3.5 Entry, and Oracle

**Files:**
- Modify: `.ds4/tree/ds4_qwen4_cuda.cuh` near `attention_group` and `ds4_gpu_qwen4_attn_decode_tensor`
- Modify: `.ds4/tree/ds4_qwen35_cuda.cuh` near the Qwen3.5 attention entries
- Modify: `.ds4/tree/ds4_gpu.h` near the Qwen3.5 attention declarations
- Test: `.ds4/tree/tests/test_qwen4_kernels.c` near `test_qwen35_attn_fa_case` and the test dispatcher

**Interfaces:**
- Consumes: existing `attention_group`, `attn_merge`, scalar attention, `ds4_cuda_attn_tokentile_arch_ok()`, and the Qwen3.5 double-reference oracle.
- Produces:
  ```c
  int ds4_gpu_qwen35_attn_short_tensor(
      ds4_gpu_tensor *out, const ds4_gpu_tensor *q, const ds4_gpu_tensor *gate,
      const ds4_gpu_tensor *kc, const ds4_gpu_tensor *vc,
      ds4_gpu_tensor *partial, bool split_scalar_fallback,
      uint32_t T, uint32_t H, uint32_t Hkv,
      uint32_t D, uint32_t pos0, float scale);
  ```
  The entry is dense, requires partial scratch, accepts only `1<=T<=8`, and returns nonzero only after the selected path succeeds. It does not retry a failed launch.

- [x] **Step 1: Add the failing split-attention oracle and focused runner**

Add `test_qwen35_attn_short()` using `test_qwen35_attn_fa_case` at `H=24`, `Hkv=4`, `D=256`. Cover `(T,pos0)` values `(1,0)`, `(8,0)`, `(1,31)`, `(2,32)`, `(8,31)`, `(1,63)`, `(1,64)`, `(1,95)`, `(1,126)`, `(4,60)`, `(4,61)`, `(4,92)`, `(4,123)`, and `(4,2600)`. These cover one split, empty trailing splits, causal rows with different lengths, and 64/65/96/127-key shapes.

Call the new entry with allocated scratch for every case. Preserve the double-oracle short-row F32-query absolute error limit `5e-5`; keep NaN-poisoned cache rows beyond `pos0+T`. Fill maximum-64-split scratch with a canary and require bytes beyond the active `T*H*splits*(D+2)` floats to remain unchanged on eligible grouped calls. Require an undersized partial tensor and a null partial pointer to return zero before launch. Compare forced `DS4_QWEN4_NO_ATTN_MM=1` runs against the generic scalar entry. Add `DS4_TEST_QWEN35_ATTN_SHORT_ONLY=1` as a test-harness-only focused runner and include the oracle in the normal CUDA suite.

- [x] **Step 2: Run the focused test and verify RED**

```bash
tools/ds4-cuda.sh make -C .ds4/tree CUDA_ARCH=sm_86 -j12 tests/test_qwen4_cuda
```

Expected: compilation fails because `ds4_gpu_qwen35_attn_short_tensor` is not declared/defined. Save the log under `.superpowers/sdd/2026-12-10-bonsai-25-split-attention/`.

- [x] **Step 3: Implement split partials and the scoped dispatch**

Change the grouped kernel signature to place `float *partial` after `out` and `unsigned splits, unsigned per` before `scale`. Use `blockIdx.z` to restrict each block to its contiguous global key range. Retain all existing tile arithmetic and masking. For `splits==1`, retain the final gated output. For `splits>1`, write `(maximum, denominator, unnormalized accumulator)` at `(((t*H+h)*splits+split)*(D+2))`; write the empty-split sentinel and zeros, and launch the existing `attn_merge` once.

Refactor the generic public body into `qwen4_attn_decode_dispatch(...)` with the generic entry's existing parameters plus final `bool allow_qwen35_short`. The generic wrapper passes false and retains its current launch decisions. Define `short_tile` only when the flag is true, the call is dense, `T<=8`, `H==24`, `Hkv==4`, and `D==256`. For an eligible short tile, require partial scratch, compute `splits=min(8,keys)` and `per=ceil(keys/splits)`, validate `T*H*splits*(D+2)*4` bytes, launch grid `(Hkv,T,splits)`, and merge when needed. Keep every existing architecture, quality-mode, diagnostic, alignment, and head-ratio check. Ineligible calls use the unchanged scalar split/merge policy.

Implement the new Qwen3.5 wrapper with null selection tensors, `sparse=false`, `stride=0`, and the opt-in flag true. Declare its dense causal/sigmoid-gate and partial-scratch contract in `ds4_gpu.h`. Update the existing large-row grouped call for the new kernel signature without changing its behavior. Do not change graph call sites in this task.

- [x] **Step 4: Run focused and existing numerical gates**

```bash
tools/ds4-cuda.sh make -C .ds4/tree CUDA_ARCH=sm_86 -j12 tests/test_qwen4_cuda
tools/ds4-cuda.sh env DS4_TEST_QWEN35_ATTN_SHORT_ONLY=1 .ds4/tree/tests/test_qwen4_cuda
tools/ds4-cuda.sh make -C .ds4/tree CUDA_ARCH=sm_86 test-qwen35-cuda-attention
```

Expected: all split cases, empty splits, canaries, bounds refusals, and forced fallbacks pass with unchanged tolerances; existing Qwen attention tests pass without modification.

- [x] **Step 5: Commit the native kernel and oracle**

```bash
git -C .ds4/tree add ds4_qwen4_cuda.cuh ds4_qwen35_cuda.cuh ds4_gpu.h tests/test_qwen4_kernels.c
git -C .ds4/tree commit -m "perf(ds4): split Bonsai short-row tensor attention"
```

### Task 2: Trunk/NextN Wiring and Strict Performance Gates

**Files:**
- Modify: `.ds4/tree/ds4.c:60683`, `:61847-61852`, and `:62177-62179`
- Test: existing Bonsai CUDA/MTP and Qwen native suites
- Create evidence only: `.superpowers/sdd/2026-12-10-bonsai-25-split-attention/attention_mean_gate.py`
- Reuse/adapt evidence only: the prior stage's `attention_bench.c` and `evidence.mk`

**Interfaces:**
- Consumes: Task 1's `ds4_gpu_qwen35_attn_short_tensor(...) -> int`.
- Produces: eight-row Qwen3.5 partial allocation and split grouped-plus-merge dispatch for dense trunk and built-in NextN short rows; generic Qwen call sites remain unchanged.

- [x] **Step 1: Record the RED performance gate and parser proof**

Copy the previous mean-gate parser and benchmark harness into the new evidence directory. Keep per-logical-call accounting of all `attention_group` and `attn_merge` durations. Add the previous unsplit limits `13.468/13.438 µs` as strict improvement checks. Add a self-test fixture with grid `z=8`, one grouped launch, and one merge per row shape; prove that omitting the merge changes the mean and that an extra unmatched merge fails validation.

Run:

```bash
python3 .superpowers/sdd/2026-12-10-bonsai-25-split-attention/attention_mean_gate.py self-test
python3 .superpowers/sdd/2026-12-10-bonsai-25-split-attention/attention_mean_gate.py gate \
  .superpowers/sdd/2026-12-10-bonsai-25-short-attention/generic-attention.0001.csv
```

Expected: parser self-test passes and the final-RMSNorm generic baseline gate is RED; preserve the raw summary.

- [x] **Step 2: Migrate exactly two production call sites and enlarge Qwen3.5 scratch**

Change only the Qwen3.5 `QWEN35_ALLOC(attn_part, ...)` row argument from `3u` to `8u`; leave the generic allocation unchanged. In `qwen35_graph_attention`, call the short entry for `T<=8` with `g->attn_part` for every row count and keep FA for `T>8`. In `builtin_mtp_forward_rows`, replace the generic dense call with the short entry and `g->attn_part`. Do not alter any other attention call site.

- [x] **Step 3: Verify production dispatch and focused regressions**

```bash
tools/ds4-cuda.sh make -C .ds4/tree CUDA_ARCH=sm_86 -j12 test-bonsai25-cuda test-bonsai25-mtp-cuda test-qwen35-cuda-attention
```

Trace the `ordinary` prompt off and with three drafts. Expected: every eligible multi-split trunk and built-in NextN call launches `attention_group` with the expected split grid followed by one `attn_merge`; one-split calls need no merge. Forced scalar runs launch the old path, and generic Qwen launch patterns do not change.

- [x] **Step 4: Run strict standalone and live performance gates**

Adapt the evidence benchmark to call the new entry for one and four rows at 64-, 65-, 96-, and 127-key shapes. Build it with the adapted `evidence.mk`, use one warm-up and at least five measured repetitions, and run the mean gate on fresh CUPTI output. Then run full-corpus parity and one warm-up plus five measured uninstrumented executions per mode.

Expected: complete grouped-plus-merge means are at most `11.085/12.638 µs` and below `13.468/13.438 µs`; exact tokens, selected-log-probability bounds, and MTP counters hold; both fresh decode medians improve. If either strict standalone gate fails, stop here, preserve evidence, reset native to `8cf37412e47e16d94a0acc4c265f398db8373915`, record the negative result in the spec/plan, and do not export.

- [x] **Step 5: Amend the single native change**

```bash
git -C .ds4/tree add ds4.c
git -C .ds4/tree commit --amend --no-edit
```

### Task 3: Regression Evidence, Export, Review, and Outer Commit

**Files:**
- Modify: `docs/reports/bonsai-2-5-27b-validation.md`
- Modify: `docs/specs/2026-12-10-bonsai-25-split-attention-design.md` status/evidence
- Modify: `docs/plans/2026-12-10-bonsai-25-split-attention.md` checkboxes/evidence
- Create: `patches/qwen35/0049-*.patch`

**Interfaces:**
- Consumes: the amended native commit and all Task 1/2 evidence.
- Produces: reconstructed patch `0049`, an updated issue 59 report, and one outer Conventional Commit.

- [x] **Step 1: Run native and sanitizer regressions**

Run Qwen host/oracle/graph, Qwen CUDA quant/recurrent/attention, Qwen4 CUDA, Bonsai host/CUDA/MTP CUDA, and compute-sanitizer memcheck on the changed short-row tests and Bonsai MTP path. Expected: all applicable suites pass and memcheck reports zero errors; record any unrelated pre-existing limitation exactly.

- [x] **Step 2: Export and reconstruct patch 0049**

```bash
devenv shell -- ds4-export
devenv shell -- ds4-export
devenv shell -- ds4-check --model qwen35
```

Expected: one new patch with `Reference`, `Upstream`, `Native-change`, `Retire-when`, final native hash in `From`, and `Carried-commits`; the second export is byte-idempotent; pristine CPU and `sm_86` CUDA reconstruction pass.

- [x] **Step 3: Run outer gates and document the measured decision**

```bash
uv run --frozen prek run --all-files --show-diff-on-failure
bash tests/ds4_tools_test.sh
uv run --frozen pytest tests/e2e/model_free \
  --cov=satyrn_agent --cov-branch --cov-report=term-missing \
  --cov-fail-under=100
```

Expected: all static hooks pass, shell 50/50 passes, and model-free tests retain 100% statement/branch coverage. Append correctness, kernel, live benchmark, and remaining-gap evidence to the validation report. Mark the spec and plan complete without claiming issue 59 is done unless both full targets pass.

- [x] **Step 4: Obtain fresh review and resolve findings**

Dispatch a fresh read-only `reviewer` with the spec, plan, complete native diff, exported patch, and validation evidence. Address every critical/important finding, rerun affected gates, and re-review amendments. No production test-only seam is acceptable.

- [x] **Step 5: Commit the outer change**

Stage only the patch series, this spec, this plan, and the validation report. Use:

```bash
git commit -m "perf(ds4): accelerate Bonsai split-key attention"
```

Verify clean outer and native worktrees. Do not push or open a PR.
