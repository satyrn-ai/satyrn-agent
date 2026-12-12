# Bonsai 2.5 Register/Warp FWHT-Q8 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reduce DS4's fused Bonsai FWHT/Q8 launch time to the pinned PrismML level without changing numerical results, public APIs, or fallback behavior.

**Architecture:** Keep the existing fused C entry and one block per row/transform block. Replace its 1,024-thread shared-memory-only butterfly with a fixed 1,024-value, 512-thread register/warp implementation, preserving DS4's post-transform normalization and planar Q8_1 encoding.

**Tech Stack:** CUDA 12.9, C++17 CUDA kernels, C native tests, Bash patch/export tools, Python 3.14 test and profiling tools.

**Spec:** `docs/specs/2026-12-09-bonsai-25-fwht-register-design.md`

## Global Constraints

- Base: outer `1b0f35ad45d2a329f6bc17200d2feb86e943a5fa`; model SHA-256 `e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431`; GPU RTX 3090 / `sm_86`.
- Preserve exact generated-token parity on all five pinned prompts in both modes, with no weakened numerical tolerances.
- Preserve MTP counters, graph eligibility, zero unexpected serial fallbacks, Q2_0, PQ2_0, non-Bonsai FP32, unsupported-model refusal, and `DS4_CUDA_MMQ=0` behavior.
- Keep the public `ds4_mmq_ptq1_0_fwht_q8` signature and all support/refusal predicates unchanged.
- Keep normalization after the butterfly. Do not change PTQ1_0 products or unrelated kernel groups.
- Use `tools/ds4-cuda.sh` for CUDA builds/tests. Export native commits through `ds4-export`; never commit `.ds4/tree` output.
- Full parity remains unmet unless MTP-off median >= 100.39 tok/s and three-draft median >= 176.71 tok/s from one warmup plus at least five measured runs.

## Review Focus

- Register lane mapping: strides 1-16 must produce the same low=sum/high=difference pairs as the current ascending shared-memory butterfly; Task 1's byte-exact fixture and stage mutation cover this.
- Cross-warp and widest stages: strides 32-512 must not drop, duplicate, or reorder values; Task 1's multi-block/multi-row fixture and boundary mutation cover this.
- Permutation/sign/normalization order: permuted GDN inputs and negative signs must produce the old bytes, with normalization only after transformation; Task 1's existing permutation and new focused oracle checks cover this.
- Planar Q8 metadata: every 32-value group's fp16 scale and exact integer sum must match the independent encoder, including zero and non-finite inputs; Task 1 owns these checks.
- Fallback and graph behavior: unsupported shapes must keep the old paths and supported graphs must capture/replay without serial fallback; Tasks 1 and 2 own the native and live gates.

---

### Task 1: Register/Warp Fused FWHT-Q8 Producer

**Files:**
- Modify: `.ds4/tree/cuda/mmq/bonsai25_fwht.cuh`
- Modify: `.ds4/tree/cuda/mmq/ds4_bonsai25_fwht.cu`
- Test: `.ds4/tree/tests/test_bonsai25_cuda.c`
- Export: `patches/qwen35/0046-perf-ds4-use-register-warp-Bonsai-FWHT-Q8.patch`
- Local evidence: `.superpowers/sdd/2026-12-09-bonsai-25-prismml-parity/`

**Interfaces:**
- Consumes: existing `source_index`, `forward_norm`, planar layout constants, and `ds4_mmq_ptq1_0_fwht_q8(...) -> int`.
- Produces: unchanged `ds4_mmq_ptq1_0_fwht_q8(...) -> int`; a private fixed-geometry device helper used only by the fused kernel.

- [x] **Step 1: Confirm the red performance gate**

Run `fwht_mean_gate.py` against the fresh DS4 and pinned PrismML off/on CSVs.
Expected: exit 1; ratios 1.599 off and 1.680 on, saved as `fwht-mean-gate-{off,on}-red.txt`.

- [x] **Step 2: Extend the fused public-oracle fixture before implementation**

Add a focused case through `ds4_gpu_bonsai25_test_fwht_q8_tensor` with eight rows and two 1024-value blocks per row. Use independent expected planar bytes from the standalone transform and `planar_encode`; assert every code byte, fp16 scale, and integer sum, retain a zero row, and include a sign flip and a value mutation at the 512-value register boundary. Extend the existing encode test rather than adding a test-only production entry.

- [x] **Step 3: Run the numerical characterization fixture**

Run `tools/ds4-cuda.sh make -C .ds4/tree CUDA_ARCH=sm_86 -j12 test-bonsai25-cuda`.
Expected: PASS on the baseline because this optimization must not change numerical behavior. The red implementation gate remains Step 1's performance failure; Step 6 adds a production-code mutation to prove the new fixture can catch a register-mapping regression.

- [x] **Step 4: Implement the fixed 1024/512 register/warp butterfly**

In `bonsai25_fwht.cuh`, add a private fused-forward helper over two register floats and shared scratch. Use warp shuffles for strides 1, 2, 4, 8, 16; shared memory for 32, 64, 128, 256; register pair arithmetic for 512. Preserve low=sum and high=difference order at every stage. Leave the standalone `butterfly` unchanged.

- [x] **Step 5: Use the helper in the fused producer**

In `ds4_bonsai25_fwht.cu`, set `THREADS=512`, load `values[0]` at `tid` and `values[1]` at `512+tid` through `source_index` and signs, call the helper, then quantize both registers with `value * norm`. Keep the existing planar index expressions, zero handling, exact integer sum, validation, C entry, and 1024-float shared allocation.

- [x] **Step 6: Prove the fixture, then run focused native correctness and memory gates**

Temporarily swap the two register values at the widest-stage boundary in the production kernel and confirm the new public-oracle fixture fails at the intended transform/Q8 bytes; restore the mutation and rerun. Then run the Bonsai CUDA and MTP CUDA suites, the Qwen CUDA suites affected by shared headers, and `compute-sanitizer --tool memcheck` for `test_bonsai25_cuda`.
Expected: the mutation fails for the intended reason; restored code passes all suites with zero memcheck errors and no changed support/refusal behavior.

- [x] **Step 7: Commit the native change and export it**

Commit only native source and tests in `.ds4/tree` with message `perf(ds4): use register warp Bonsai FWHT Q8`. Run `devenv shell -- ds4-export` from the outer worktree, then `devenv shell -- ds4-check --model qwen35`.
Expected: patch 0046 is created; reconstruction passes; outer tree contains no generated scratch files.

### Task 2: Live Parity, Fresh Profile, and Throughput

**Files:**
- Modify: `docs/reports/bonsai-2-5-27b-validation.md`
- Local evidence: `.superpowers/sdd/2026-12-09-bonsai-25-prismml-parity/`

**Interfaces:**
- Consumes: Task 1's exported native head and local baseline traces/scripts.
- Produces: fresh off/on parity JSONL, CUPTI CSVs, performance-gate results, and uninstrumented benchmark summaries.

- [x] **Step 1: Run all five prompts in both decode modes**

Use the pinned model/reference with MTP off and on/three drafts/`p_min=0`, graphs at their default.
Expected: 10/10 prompt results pass, exact generated tokens, unchanged per-prompt MTP counters, no truncation or unexpected serial fallback.

- [x] **Step 2: Repeat the decode-only CUPTI profile**

Apply `profile-decode-marker.diff` only to the scratch tree, rebuild the live harness, and rerun `ordinary` off/on using `commands.txt`. Reverse the marker immediately afterward.
Expected: clean tracer exits, complete nonzero CSVs, exact parity; native source has no marker modification.

- [x] **Step 3: Run the green performance gate and group comparison**

Run `fwht_mean_gate.py` for both modes and recompute the kernel groups and first-to-last host gaps.
Expected: DS4 mean no longer exceeds PrismML for the fused kernel. Record total group time, launch counts, ratios, and the single-trace/different-window limitations. If the gate remains red, inspect the kernel before proceeding to throughput claims.

Result: **RED** at 1.021x off and 1.075x on after inspection and the exported unpermuted-load specialization. The stage proceeds to throughput with this residual gate explicitly recorded; full issue 59 parity remains unmet.

- [x] **Step 4: Benchmark one warmup plus five measured runs per mode**

Use fresh full-model executions, default graphs, and three drafts when enabled.
Expected: publish median and inclusive range for decode and prefill, all prompts passing, stable MTP counters, and comparison with 73.006/136.783 tok/s baselines and 100.39/176.71 targets. Do not use traced runs as throughput samples.

- [x] **Step 5: Update the validation report**

Add the exact native/outer identities, commands, correctness results, launch shapes, before/after groups, host gaps and limitations, benchmark evidence, and remaining gaps. State explicitly whether full issue 59 parity is met; do not claim it from kernel gains alone.

### Task 3: Compatibility Gates and Branch Review

**Files:**
- Review: patch 0046 and `docs/reports/bonsai-2-5-27b-validation.md`
- Local evidence: `.superpowers/sdd/2026-12-09-bonsai-25-prismml-parity/`

**Interfaces:**
- Consumes: Tasks 1-2 commits and evidence.
- Produces: a clean, reviewable stacked branch for PR #58's base.

- [x] **Step 1: Run portable and native compatibility suites**

Run the complete static gate, portable shell suite, model-free suite with 100% coverage, applicable abnormal/refusal suites, Bonsai host/MTP suites, Qwen regressions, Q2_0/PQ2_0/FP32/`DS4_CUDA_MMQ=0` cases, and CPU/CUDA reconstruction builds.
Expected: all applicable gates pass with counts recorded.

- [x] **Step 2: Review the final diff and generated artifacts**

Check `git status`, `git diff --check`, exported patch identity, and the canonical `ds4-check --model qwen35` result.
Expected: only intended patches/spec/plan/report changes; no scratch-tree files, build output, core dumps, or profiling artifacts staged.

- [x] **Step 3: Request a fresh adversarial review**

Use the canonical `reviewer` role with the issue requirements, design, plan, base/head refs, diff, and evidence. Address Critical and Important findings through focused red/green checks.
Expected: no unresolved Critical or Important findings.

Result: the fresh reviewer found no Critical issues and one Important issue: patches 0046-0047 lacked the required ledger metadata and PrismML provenance. The two native messages were reworded without changing either tree, the patches were re-exported in outer commit `6377c640dea7d158b409443abbc5df0df0df4f9a`, and a second export was byte-idempotent. Canonical `ds4-check --model qwen35` passed after the correction. No Critical or Important finding remains unresolved.

- [x] **Step 4: Commit documentation and report readiness**

Commit the spec, plan, and validation report separately from mechanical formatting. Report the measured result and remaining issue 59 work; do not open or retarget a PR without user approval.

Result: the final documentation state passed all 23 static hooks after the review metadata correction. The report retains the red fused-kernel gate and both unmet decode targets; issue 59 remains open and no PR was opened or retargeted.
