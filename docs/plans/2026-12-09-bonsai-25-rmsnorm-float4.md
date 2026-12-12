# Bonsai 2.5 Float4 RMSNorm Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a Bonsai-only, register-cached float4 weighted RMSNorm that improves decode without changing Qwen or weakening exact live parity.

**Architecture:** A tri-state public native entry in `ds4_bonsai25_cuda.cuh` owns validation and the 1024-thread kernel. A small CUDA-only helper in `ds4.c` tries it for Bonsai, falls back only on unsupported inputs, and leaves every other backend and model on the generic operation.

**Tech Stack:** CUDA C++, C host/device tests, Python 3 evidence-only CSV analysis, existing `ds4-cuda.sh` and live Bonsai harnesses.

**Spec:** `docs/specs/2026-12-09-bonsai-25-rmsnorm-float4-design.md`

## Global Constraints

- Work in the existing clean worktree `.worktrees/bonsai-25-prismml-parity`; use `sm_86`, the pinned model, and PrismML `41c86f7d6d0ab27c5d0529958d7ee7aa3091309f`.
- Only Bonsai `n=5120`, `1..8` rows, aligned F32 tensors use the new kernel. Do not change generic RMSNorm, residual addition, other model families, or non-CUDA behavior.
- Match the approved PrismML float4/FMA/reduction order. Do not claim bit equality with DS4's old scalar reduction.
- Exact five-prompt tokens, existing log-probability bounds, built-in MTP counters, and memcheck are mandatory. No production test switch or test-only production seam.
- Strict standalone targets are 3.590287 us off and 3.213649 us on. A red strict gate must be reported. Full issue targets remain 100.39 and 176.71 tok/s.
- Evidence belongs in `.superpowers/sdd/2026-12-09-bonsai-25-rmsnorm-float4/`; do not stage evidence, build output, scratch traces, or the decode marker.
- Export native work as patch `0048` with complete provenance. Do not open, merge, or retarget a PR.

## Review Focus

- **In-place second-vector overwrite:** every input must be loaded before any output store. Task 1's exact in-place test and early-store mutation pin this.
- **Tail at vector 1024:** threads below 256 own the second `float4`; Task 1's host-emulated outputs and omitted-second-vector mutation pin all 5120 values.
- **Cross-warp reduction:** all 32 partials contribute in the approved shuffle order. Task 1's reduction mutation and mixed-magnitude rows pin this.
- **Unsupported layout fallback:** zero rows, rows above 8, other widths, short buffers, misalignment, and partial overlap must not modify output. Task 1 pins refusal; Task 2's CUPTI and Qwen suites pin production dispatch.
- **Non-finite input:** NaN/infinity must propagate without a new sanitizer. Task 1 checks their classes and bit behavior explicitly.

---

### Task 1: Float4 Kernel and Public Native Entry

**Files:**
- Modify: `.ds4/tree/ds4_bonsai25_cuda.cuh`
- Modify: `.ds4/tree/ds4_gpu.h`
- Test: `.ds4/tree/tests/test_bonsai25_cuda.c`
- Evidence: `.superpowers/sdd/2026-12-09-bonsai-25-rmsnorm-float4/rms_norm_bench.c`

**Interfaces:**
- Consumes: existing `ds4_gpu_tensor`, model-map weight resolution, `cuda_decode_stream()`, `cuda_ok()`, and qwen35 CUDA test helpers.
- Produces:
  ```c
  int ds4_gpu_bonsai25_rms_norm_weight_rows_tensor(
      ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
      const void *model_map, uint64_t model_size, uint64_t weight_offset,
      uint32_t n, uint32_t rows, float eps);
  ```
  Return `1` for an accepted launch, `0` for unsupported input before launch, and `-1` for a supported launch failure.

- [x] **Step 1: Record the baseline and red dispatch/performance evidence**

Create the evidence directory. Add `rms_norm_bench.c`, modeled on the FWHT evidence harness, using the generic public weighted-rows entry with fixed model-mapped F32 weights for rows `1,2,4,8`, 20 warmups, and 100 measured launches per shape. Build it with the same CUDA compiler/link inputs as `test_bonsai25_cuda`, trace it with the existing CUPTI preload, and save the baseline CSV and command output in the evidence directory.

Also save the current DS4 mean from `live-specialized-{off,on}-decode.0001.csv`. Expected: about 10.643 us off and 10.164 us on; no specialized kernel exists.

- [x] **Step 2: Write the failing public-entry tests**

Add `check_rms_norm_float4()` and `check_rms_norm_float4_refusals()` to `test_bonsai25_cuda.c` and call them from `main`. Cover `5120 x 1,2,3,4,8`, out-of-place and exact in-place calls, all-zero rows, mixed magnitudes, negative values, non-unit learned weights, changed inputs on repeated calls, output guards, and NaN/infinity classes.

Compute expected values independently in the test with the approved float4 expression, per-thread order, and 32-warp shuffle reduction. Assert binary32 equality with that emulation and a scale-aware `1e-5` bound against an independent double-precision weighted RMSNorm. Refusal cases must leave canaries unchanged for null/short tensors, invalid model ranges, `n!=5120`, `rows=0`, `rows=9`, misaligned pointers, and partial overlap.

Add only the declaration and a temporary `return 0` native stub so the test links. Run:
```bash
tools/ds4-cuda.sh make -C .ds4/tree CUDA_ARCH=sm_86 -j12 test-bonsai25-cuda
```
Expected: FAIL because the accepted baseline returns `0` and writes no result.

- [x] **Step 3: Implement validation and the fixed-geometry kernel**

Implement the interface in `ds4_bonsai25_cuda.cuh`. Validate overflow-checked byte counts and all Step 2 cases before launch. Accept exact `out==x` or disjoint ranges.

Name the kernel `bonsai25_rms_norm_weight_float4_kernel`. Use one 1024-thread block per row and 32 shared floats. Load vector `tid` for every thread and vector `tid+1024` only for `tid<256` into two register `float4` values before any store. Use `__fmaf_rn`, `__fadd_rn`, `__fmul_rn`, `__fdiv_rn`, and `rsqrtf` to reproduce the approved arithmetic. Reduce with XOR offsets `16,8,4,2,1`, store 32 warp partials, and repeat that shuffle reduction across the partials. Write `(scale*x)*weight` through aligned `float4` stores.

- [x] **Step 4: Prove the tests catch implementation mutations and then pass**

Temporarily apply each discriminating mutation separately: reorder one vector's sum, omit the second vector, store the first output before loading the second input, and change the final warp reduction. Run the focused Bonsai CUDA test after each and record its intended failure; restore the source before the next mutation.

With the implementation restored, rerun Step 2's command. Expected: all Bonsai CUDA tests PASS. Run:
```bash
tools/ds4-cuda.sh make -C .ds4/tree CUDA_ARCH=sm_86 test-bonsai25-host
```
Expected: all host tests PASS.

- [x] **Step 5: Benchmark the public entry and run memcheck**

Extend the evidence harness to select generic or specialized through its argv, without changing production code. Repeat the same pointers, inputs, warmups, and 100 launches for rows `1,2,4,8`; save both CSVs and a per-shape mean comparison.

Run:
```bash
tools/ds4-cuda.sh compute-sanitizer --tool memcheck .ds4/tree/tests/test_bonsai25_cuda
```
Expected: `ERROR SUMMARY: 0 errors`. Save evidence; do not stage the harness or traces.

- [x] **Step 6: Commit the native kernel**

```bash
git -C .ds4/tree add ds4_bonsai25_cuda.cuh ds4_gpu.h tests/test_bonsai25_cuda.c
git -C .ds4/tree commit -m "perf(ds4): add float4 Bonsai RMSNorm"
```

### Task 2: Bonsai-Only Production Dispatch

**Files:**
- Modify: `.ds4/tree/ds4.c` near `qwen35_graph_forward_tokens`
- Test: `.ds4/tree/tests/test_bonsai25_cuda.c` and existing Qwen/host suites
- Evidence: `.superpowers/sdd/2026-12-09-bonsai-25-rmsnorm-float4/rms_norm_mean_gate.py`

**Interfaces:**
- Consumes: Task 1's tri-state entry and existing `ds4_gpu_rms_norm_weight_rows_tensor(...) -> int`.
- Produces:
  ```c
  static bool qwen35_graph_rms_norm_weight_rows(
      ds4_gpu_tensor *out, const ds4_gpu_tensor *x, const ds4_model *m,
      uint64_t weight_offset, uint32_t n, uint32_t rows, float eps);
  ```

- [x] **Step 1: Add and prove the red production-launch gate**

Create evidence-only `rms_norm_mean_gate.py`. It must require the specialized marker `bonsai25_rms_norm_weight_float4_kernel`, reject any `rms_norm_weight_kernel` launch in a new Bonsai decode trace, and compare the specialized mean with the pinned PrismML standalone kernel whose mangled name starts `_Z12rms_norm_f32ILi1024ELi4ELb1`; do not match `add_rms_norm_f32`. Give it the exact per-mode targets from Global Constraints and verify it against small valid/missing/generic-only CSV fixtures with `python3 -m py_compile` and direct runs; no permanent test is needed for this one-off evidence script.

Run it on the pre-dispatch DS4 ordinary trace. Expected: FAIL with no specialized launches and the generic kernel still present.

- [x] **Step 2: Implement the dispatch helper and replace three calls**

Under `#if !defined(__APPLE__) && !defined(DS4_ROCM_BUILD) && !defined(DS4_NO_GPU)`, call Task 1's entry only when `ds4_model_is_bonsai25()` is true. Return `true` for `1`, `false` for `-1`, and reach the generic entry only for `0`. Other builds go directly to the generic entry.

Replace only the attention, FFN, and output weighted-RMSNorm calls in `qwen35_graph_forward_tokens` with the helper. Do not alter any other RMSNorm call site.

- [x] **Step 3: Run native dispatch and non-Bonsai regressions**

```bash
tools/ds4-cuda.sh make -C .ds4/tree CUDA_ARCH=sm_86 -j12 test-bonsai25-cuda test-bonsai25-host
tools/ds4-cuda.sh make -C .ds4/tree CUDA_ARCH=sm_86 -j12 test-qwen35-cuda-quant test-qwen35-cuda-recurrent test-qwen35-cuda-attention
```
Expected: all PASS. These suites plus Task 1's unchanged generic entry verify that Qwen behavior did not change.

- [x] **Step 4: Prove live production launches and exact ordinary parity**

Apply `profile-decode-marker.diff` temporarily, build `tests/test_bonsai25_live`, and trace ordinary decode off and three-draft on using the commands in `.superpowers/sdd/2026-12-09-bonsai-25-fwht-register/task-2-commands.txt`, substituting this stage's evidence paths and gate. Reverse the marker immediately afterward, including on failure, and require `git -C .ds4/tree diff --exit-code -- tests/test_bonsai25_live.c`.

Run `rms_norm_mean_gate.py` on both traces. Expected: specialized launches serve every weighted norm, zero generic weighted-norm launches, exact ordinary tokens and counters. Record the strict mean result; do not hide a red 3.590287/3.213649 us target.

- [x] **Step 5: Amend dispatch into the single native stage commit**

```bash
git -C .ds4/tree add ds4.c
git -C .ds4/tree commit --amend --no-edit
```

The final native history has one RMSNorm commit, so export creates exactly one new patch.

### Task 3: Live Acceptance, Patch Export, and Validation Report

**Files:**
- Create: `patches/qwen35/0048-perf-ds4-add-float4-Bonsai-RMSNorm.patch`
- Modify: `docs/reports/bonsai-2-5-27b-validation.md`
- Modify: `docs/plans/2026-12-09-bonsai-25-rmsnorm-float4.md` checkboxes
- Evidence: `.superpowers/sdd/2026-12-09-bonsai-25-rmsnorm-float4/`

**Interfaces:**
- Consumes: the final native commit, the specialized public entry, and the evidence gates from Tasks 1-2.
- Produces: byte-idempotent patch `0048`, reconstructed-tree verification, and a measured stop decision for issue 59.

- [x] **Step 1: Run full live parity and fresh uninstrumented benchmarks**

Build `tests/test_bonsai25_live`. Run all five prompts off and three-draft on at `p_min=0` with the pinned model and reference. Require exact tokens, existing log-probability bounds, and stable built-in counters.

Using the loop in the FWHT `task-2-commands.txt`, run one warmup plus five fresh full-corpus measured executions per mode. Save every JSONL/log pair. Aggregate per-prompt and ordinary decode medians/ranges. Required: ordinary medians improve over 75.945 and 138.809 tok/s; retain 100.39 and 176.71 tok/s as the full issue targets. If medians regress, stop and do not export the optimization as accepted.

- [x] **Step 2: Run the complete native and memory gates**

Run Bonsai CUDA, Bonsai MTP CUDA, Bonsai host, Qwen host/oracle/graph, Qwen CUDA quant/recurrent/attention, and memcheck on the final native tree. Run ordinary live calls with default graphs and `DS4_CUDA_DECODE_GRAPHS=0`. Expected: all applicable suites pass, exact tokens/counters remain stable, and memcheck reports zero errors. Preserve the pre-existing Qwen4 CUDA Q4_K `multi gemv` limitation if reproduced; do not claim it passes.

- [x] **Step 3: Export patch 0048 with provenance and verify reconstruction**

```bash
devenv shell -- ds4-export
devenv shell -- ds4-check --model qwen35
```

Ensure patch `0048` contains only the intended native files and includes `Reference`, `Upstream`, `Native-change: ds4_bonsai25_cuda.cuh,ds4.c,ds4_gpu.h,Makefile,tests/test_bonsai25_cuda.c,tests/test_bonsai25_rms_norm_dispatch.c`, `Retire-when`, and `Carried-commits`, with the final native hash in `From`. Pin PrismML `41c86f7d6d0ab27c5d0529958d7ee7aa3091309f` and its `norm.cu`/`common.cuh` arithmetic. Repeat export and require no byte changes. Reconstruct and test pristine CPU and `sm_86` CUDA trees.

- [x] **Step 4: Run outer regression gates**

```bash
uv run --frozen prek run --all-files --show-diff-on-failure
bash tests/ds4_tools_test.sh
uv run --frozen pytest tests/e2e/model_free --cov=satyrn_agent --cov-branch --cov-report=term-missing --cov-fail-under=100
```
Expected: all static hooks pass, shell 50/50, and model-free tests pass with 100% statement and branch coverage.

- [x] **Step 5: Record evidence and stop decision**

Append a dated RMSNorm section to `docs/reports/bonsai-2-5-27b-validation.md` with native/outer hashes, synthetic and live launch counts/means, strict target results, all benchmark medians/ranges, exact parity/counters, memcheck, static/reconstruction results, and remaining grouped deficits. Distinguish standalone RMSNorm from PrismML's add-fused norms. State whether issue 59 remains open; do not call strict or full parity green without evidence. Mark completed plan checkboxes.

- [x] **Step 6: Commit the outer patch and report**

```bash
git add patches/qwen35/0048-perf-ds4-add-float4-Bonsai-RMSNorm.patch docs/reports/bonsai-2-5-27b-validation.md docs/plans/2026-12-09-bonsai-25-rmsnorm-float4.md docs/specs/2026-12-09-bonsai-25-rmsnorm-float4-design.md
git commit -m "perf(ds4): optimize Bonsai weighted RMSNorm"
```
Expected: outer and native worktrees are clean, repeated export is idempotent, and no PR action occurs.
