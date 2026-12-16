# Bonsai 2.5 Decode Parity Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Close Bonsai 2.5 PTQ1_0 decode throughput gaps to PrismML while preserving greedy token parity and truthful MTP measurements.

**Architecture:** Correct the live MTP counters, then optimize measured native stages independently: pair the F32 GDN projections, move finite handling into the planar PTQ product, and fuse FWHT with planar Q8 production. Re-run the pinned live corpus and benchmark after each kernel stage; attempt static GDN graph capture only if the remaining evidence justifies it.

**Tech Stack:** C11, C++17/CUDA, native DS4/GGML kernels, CUDA Graphs, Make, Python 3 for benchmark aggregation, `ds4-export`, shell and Python project checks.

**Spec:** `docs/specs/2026-12-06-bonsai-25-decode-parity-design.md`

## Global Constraints

- Work in `.worktrees/bonsai-25-cuda-performance` on `feat/bonsai-25-decode-parity`; keep exactly one writer in this checkout.
- Do not rebase, force-push, or change the Bonsai packing, Q8 encoding, transform normalization, fallback behavior, or accepted row cap of eight.
- Preserve `sumi - isum` and non-FFMA block accumulation in PTQ products. Use independent CPU references and mutation checks rather than production output as its own oracle.
- Do not change token tolerances or model fixtures to obtain parity. Every live claim requires five of five prompts, zero token mismatches, and no truncation.
- Benchmark on the pinned `NVIDIA GeForce RTX 3090`, `sm_86`, PTQ1_0, five 24-token prompts: one warmup plus five fresh measured runs per mode. Targets are **100.39 decode tok/s MTP-off** and **176.71 tok/s with three drafts**.
- Keep generated `.ds4/tree` changes local until `tools/ds4-export --force`. Run project commands from the repository root through devenv/uv; run CUDA commands through `tools/ds4-cuda.sh`.
- Do not commit `.ds4/tree`, model files, sanitizer logs, benchmark logs, or other generated output. Record evidence summaries in the validation report and logs under ignored scratch storage.
- Export patches with an `Upstream:` or `Native-change:` trailer and `Retire-when:`. Do not patch upstream PrismML files.
- Do not silently accept throughput below the targets. If the targets remain unmet after the justified stages, stop with measurements and obtain an author decision.

## Review Focus

- Cumulative counters that reset or move backward must fail closed rather than underflow; Task 1 pins ordinary, zero, and underflow deltas plus live per-prompt output.
- Short, odd, or unaligned GDN inputs must not corrupt adjacent outputs or silently use the wrong weight; Task 2 pins tails, guards, refusal cases, and one-row versus verification-row equality.
- All-zero and non-finite transformed activations must remain finite without a separate sanitize launch; Tasks 3 and 4 pin zero-block Q8 output, extreme outputs, and kernel counts.
- Unsupported fused shapes and reused pool storage must retain the old path and guard bytes; Task 4 pins dispatch support, fallbacks, graph reuse, and independent numerical references.
- Captured GDN state must not reuse stale inputs, weights, dead graphs, or unfinalized results; Task 5 pins changing inputs, changed weights, final replay, abort/rebuild, and live opt-out.

---

### Task 1: Report Per-Prompt MTP Deltas

**Files:**
- Modify: `.ds4/tree/tests/bonsai25_test.h`
- Modify: `.ds4/tree/tests/test_bonsai25_host.c`
- Modify: `.ds4/tree/tests/test_bonsai25_live.c`
- Export: `tools/patches/series.conf`, `tools/patches/*.patch`
- Document: `docs/reports/bonsai-2-5-27b-validation.md`

**Interfaces:**
- Produces: `bonsai25_mtp_counters`, containing `uint64_t drafts_offered`, `verify_calls`, `verify_rows`, and `serial_calls`.
- Produces: `bool bonsai25_mtp_counters_delta(const bonsai25_mtp_counters *before, const bonsai25_mtp_counters *after, bonsai25_mtp_counters *delta)`; returns false for null pointers or any `after` field smaller than `before`.
- Later live checks consume per-prompt deltas rather than cumulative endpoint totals.

- [ ] **Step 1: Add the failing counter test**

Add a stub for `bonsai25_mtp_counters_delta` that returns false, then add `test_bonsai25_mtp_counter_delta` to the existing host suite. Assert `{7,5,19,2}` to `{11,9,31,3}` yields `{4,4,12,1}`, equal endpoints yield all zeros, null arguments return false, and decreasing each of the four fields returns false without modifying a sentinel delta.

- [ ] **Step 2: Watch the counter test fail**

Run: `tools/ds4-cuda.sh make -C .ds4/tree CUDA_ARCH=sm_86 test-bonsai25-host`

Expected: FAIL because the stub rejects the ordinary positive delta; compile and linkage succeed.

- [ ] **Step 3: Implement checked subtraction and live snapshots**

Implement field-wise checked subtraction in `bonsai25_test.h`. In `test_bonsai25_live.c`, when MTP is on, read `ds4_session_builtin_mtp_metrics` and `ds4_session_builtin_mtp_verify_stats` after prefill and before decode into `before`; repeat after decode into `after`. Require nondecreasing counters, add the delta to corpus totals, and print that prompt's delta. Stop on underflow. Preserve `max_rows` as the maximum across calls.

- [ ] **Step 4: Verify the host fix and both live modes**

Run the host target again; expected PASS. Then run the existing five-prompt live harness with MTP off and with `BONSAI25_MTP_MODE=on BONSAI25_MTP_DRAFT_TOKENS=3 BONSAI25_MTP_P_MIN=0` using the pinned PTQ1_0 model and `BONSAI25_DEVICE_NAME='NVIDIA GeForce RTX 3090'`.

Expected: both modes pass five of five with zero token mismatches. The on-mode per-prompt deltas sum exactly to the corpus totals and remain nonzero, without cumulative jumps at later prompts.

- [ ] **Step 5: Commit the native counter fix**

```bash
git -C .ds4/tree add tests/bonsai25_test.h tests/test_bonsai25_host.c tests/test_bonsai25_live.c
git -C .ds4/tree commit -m "fix(ds4): report per-prompt Bonsai MTP metrics"
```

- [ ] **Step 6: Export and commit the downstream evidence**

Run `tools/ds4-export --force`. Verify the new patch has complete provenance trailers, then commit only the series/patch and counter-evidence report changes with `fix(ds4): export Bonsai MTP counter correction`.

---

### Task 2: Pair the F32 GDN Alpha/Beta Projection

**Files:**
- Create: `.ds4/tree/cuda/qwen4_gdn_f32.cu`
- Create: `.ds4/tree/cuda/qwen4_gdn_f32.cuh`
- Modify: `.ds4/tree/cuda/qwen4_gdn.cu`
- Modify: `.ds4/tree/ds4_gpu.h`
- Modify: `.ds4/tree/Makefile` and `.ds4/tree/CMakeLists.txt` for the new native object and header dependencies
- Modify: `.ds4/tree/tests/test_bonsai25_cuda.c`
- Modify: `.ds4/tree/tests/test_qwen4_kernels.c`
- Export: `tools/patches/series.conf`, `tools/patches/*.patch`
- Document: `docs/reports/bonsai-2-5-27b-validation.md`

**Interfaces:**
- Produces: `int ds4_gpu_qwen4_gdn_alpha_beta_f32_tensor(ds4_gpu_tensor *ga, ds4_gpu_tensor *gb, const ds4_gpu_tensor *mixed, const void *map, uint64_t size, uint64_t alpha_offset, uint64_t beta_offset, uint32_t T, uint32_t K, uint32_t Hv)`; returns 1 on success and 0 on refusal or launch failure.
- The CUDA kernel resolves `(token, head, K)` once and accumulates both F32 dot products in the same order for every `T`.
- The GDN front uses this entry only for F32 with `1 <= T <= 8`; other types and row counts retain the existing path.

- [ ] **Step 1: Add failing numerical and launch tests**

Declare the public entry and add direct tests through `test_bonsai25_cuda.c`. Compare `ga` and `gb` with an independent double-precision CPU dot reference for `T={1,2,4,8}`, `K=5120`, `Hv=48`; add `T=3,K=127,Hv=5` and deliberately offset/unaligned device views. Assert zero rows produce zeros, `ga` does not overwrite `gb`, and guard bytes remain unchanged.

Add refusal cases for null tensors, zero `T/K/Hv`, `T=9`, short input/output storage, truncated alpha/beta weights, and overflowing weight ranges. Add an F32 Bonsai-shaped GDN front case to `qwen35_graph_gdn`, comparing one-row results with multi-row verification and byte guards.

- [ ] **Step 2: Watch the new tests fail**

Run:

```bash
tools/ds4-cuda.sh make -C .ds4/tree CUDA_ARCH=sm_86 test-bonsai25-cuda test-qwen4-kernels
```

Expected: the new entry is absent or its stub returns 0, so the new pair/front assertions fail while existing cases still build.

- [ ] **Step 3: Implement the paired projection and F32 dispatch**

Implement one CUDA block per GDN head. Use vectorized `float4` activation/weight reads only when `K` and all involved addresses satisfy their alignment contract; otherwise use a scalar tail/path that covers odd `K` and unaligned views without reading out of bounds. Resolve each weight once with `qwen4_cuda::weight`, check both complete `[T,Hv,K]` ranges, and return failure after any launch error.

In the GDN front, replace only the F32 decode/pre-fill pair with the new public entry. Preserve the old F16/BF16 and unsupported-row branches and all existing output state behavior.

- [ ] **Step 4: Run focused native and memory checks**

Re-run the two targets from Step 2; expected PASS. Run the Bonsai CUDA binary and Qwen4 kernel binary under `compute-sanitizer --tool memcheck --leak-check=no`; expected `ERROR SUMMARY: 0 errors`. Mutate the independent reference to use beta weights for both outputs and confirm the paired-output test fails, then restore it.

- [ ] **Step 5: Run live parity and the stage benchmark**

Build `tests/test_bonsai25_live`, then run one warmup plus five fresh measured runs for MTP off and on (`3/0`) using the exact benchmark loop recorded in the validation report. Store logs under `.superpowers/sdd/2026-12-06-bonsai-25-decode-parity/`.

For each run compute prefill tok/s as total prompt tokens divided by total prefill time and decode tok/s as generated tokens divided by decode time. Report median and inclusive range over the five measured runs. Require five-of-five parity in every run and compare decode medians with `61.08` off and `98.70` on. Record paired-projection versus old GDN projection timings from the stage profiler.

- [ ] **Step 6: Commit and export the native stage**

Commit native files with `perf(ds4): pair F32 GDN alpha beta projections`. Run `tools/ds4-export --force`, review the patch trailers and generated series, then commit exported files and measured evidence with `perf(ds4): export paired Bonsai GDN projection`.

---

### Task 3: Make PTQ1_0 Planar Products Emit Finite Values Directly

**Files:**
- Modify: `.ds4/tree/cuda/mmq/mmvq_ptq1_0.cuh`
- Modify: `.ds4/tree/cuda/mmq/ds4_mmq.cu`
- Modify: `.ds4/tree/tests/test_cuda_q8_0_gemv.cu`
- Modify: `.ds4/tree/tests/test_bonsai25_cuda.c`
- Export: `tools/patches/series.conf`, `tools/patches/*.patch`
- Document: `docs/reports/bonsai-2-5-27b-validation.md`

**Interfaces:**
- `ds4_mmq_ptq1_0_dense_vec` keeps its existing signature, pool ownership, strides, dispatch, and fallback.
- Every successful PTQ1_0 planar output is finite; an output column is zero exactly when the old sanitize pass would have zeroed that column.

- [ ] **Step 1: Add a failing launch-count contract and finite-output coverage**

In the CUDA C++ MMQ test, warm the planar path, capture `ds4_mmq_ptq1_0_dense_vec`, and count CUDA graph kernel nodes independently of memset nodes. Assert the optimized contract of **two kernel nodes**: planar Q8 quantization and PTQ product. The current separate sanitize launch makes this fail.

Through the public Bonsai PTQ tensor entry, add `+FLT_MAX`, `-FLT_MAX`, `+infinity`, `-infinity`, and mixed NaN payload cases across several output columns. Assert each affected column is zero and unrelated columns retain independent CPU-reference values and guard bytes.

- [ ] **Step 2: Watch the launch-count test fail**

Run: `tools/ds4-cuda.sh make -C .ds4/tree CUDA_ARCH=sm_86 test-cuda-q8-0-gemv test-bonsai25-cuda`

Expected: the graph reports three kernel nodes rather than two. Finite-output assertions may already pass through the old sanitize pass; retain them as regression coverage, not as the RED proof.

- [ ] **Step 3: Move the guard into the product and remove the old launch**

Apply `isfinite(result) ? result : 0.0f` to each completed PTQ1_0 planar result before storage. In `ds4_mmq_ptq1_0_dense_vec`, skip `ds4_bonsai25_sanitize_f32_cuda` only for the planar PTQ branch; retain it for non-planar paths and other types. Do not change quantization, dot accumulation, fallback, or output layout.

- [ ] **Step 4: Verify behavior and the removed launch**

Re-run both targets; expected PASS, two kernel nodes, finite outputs, and unchanged guards. Run both binaries under memcheck and require zero errors. Profile the existing stage entry and record the removed sanitize launches.

- [ ] **Step 5: Commit and export**

Commit native files with `perf(ds4): fuse PTQ planar finite output guards`. Export with `tools/ds4-export --force`, then commit the patch and evidence with `perf(ds4): export PTQ planar epilogue guard`.

---

### Task 4: Fuse FWHT and Planar Q8 Activation Production

**Files:**
- Create: `.ds4/tree/cuda/mmq/bonsai25_fwht.cuh` for the shared device FWHT implementation
- Create: `.ds4/tree/cuda/mmq/ds4_bonsai25_fwht.cu` for the fused FWHT/planar-Q8 kernel
- Modify: `.ds4/tree/cuda/ds4_bonsai25_cuda.cu` to consume the shared FWHT device helper
- Modify: `.ds4/tree/cuda/ds4_bonsai25_cuda.cuh` for the public fused tensor wrapper
- Modify: `.ds4/tree/cuda/mmq/ds4_mmq.cu`
- Modify: `.ds4/tree/cuda/mmq/ds4_mmq.h`
- Modify: `.ds4/tree/ds4.c` for `qwen4_graph_gemv` dispatch
- Modify: `.ds4/tree/ds4_gpu.h`
- Modify: `.ds4/tree/Makefile` and `.ds4/tree/CMakeLists.txt` for the new object/headers
- Modify: `.ds4/tree/tests/test_bonsai25_cuda.c`
- Modify: `.ds4/tree/tests/test_qwen4_kernels.c`
- Modify: `.ds4/tree/tests/test_cuda_q8_0_gemv.cu`
- Export: `tools/patches/series.conf`, `tools/patches/*.patch`
- Document: `docs/reports/bonsai-2-5-27b-validation.md`

**Interfaces:**
- Produces: `int ds4_mmq_ptq1_0_fwht_supported(int N, int K, uint32_t block)`; true only for `1 <= N <= 8`, planar-supported `K/N`, `block == 1024`, `K % 1024 == 0`, and representable launch geometry.
- Produces: `int ds4_mmq_ptq1_0_dense_vec_fwht(const void *W, const float *X, const float *signs, float *out, int M, int N, int K, uint32_t sign_offset, uint32_t block, uint32_t perm_hd, uint32_t perm_nk, uint32_t perm_rep, cudaStream_t stream)`; returns 0 on success and a nonzero existing MMQ error code on failure.
- Produces: `int ds4_gpu_bonsai25_ptq1_0_fwht_mm_supported(uint32_t T, uint32_t K, uint32_t block)`; the public DS4 support query used by `qwen4_graph_gemv`, wrapping the MMQ query without launching work.
- Produces: `int ds4_gpu_bonsai25_ptq1_0_fwht_mm_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, const ds4_gpu_tensor *signs, uint32_t sign_offset, const void *map, uint64_t size, uint64_t offset, uint32_t T, uint32_t K, uint32_t M, uint32_t block, uint32_t perm_hd, uint32_t perm_nk, uint32_t perm_rep)`; returns 1 on success and 0 on refusal/failure.
- `qwen4_graph_gemv` selects the fused tensor entry for forward PTQ1_0 transforms when the support query succeeds. All other shapes and the non-zero transform-metadata inverse direction retain the old transform plus product.
- The fused Q8 layout remains eight 16-byte code planes followed by four half2 `(scale, exact integer sum)` pairs per 128-value block.

- [ ] **Step 1: Add failing fused-transform numerical tests**

Add direct tests through the new public tensor entry. Compare against the existing independent CPU forward FWHT -> Q8 encode -> exact integer PTQ product reference for `T={1,2,4,8}`, `K={1024,5120}`, small `M`, all three valid permutations, and nonzero `sign_offset`. Include zero inputs, odd sign patterns, and non-finite sources. Assert zero all-sign/all-value blocks encode scale zero and integer sum zero.

Test short input/sign/output storage, short weight range, null pointers, `T=0/9`, non-1024-aligned `K`, and `block != 1024`; assert failure or support-query false without guard writes. Add Qwen4 graph-oracle cases comparing fused forward output with the actual old transform/product oracle and proving inverse/unsupported cases still take the old path.

Extend the Task 3 graph-kernel-count test to call the fused MMQ entry and require **two kernel nodes** total: fused FWHT/Q8 and PTQ product.

- [ ] **Step 2: Watch the fused tests fail**

Run:

```bash
tools/ds4-cuda.sh make -C .ds4/tree CUDA_ARCH=sm_86 test-bonsai25-cuda test-qwen4-kernels test-cuda-q8-0-gemv
```

Expected: the new support/fused entries are absent or stubs fail, while the old-path controls still pass.

- [ ] **Step 3: Implement the shared FWHT and fused planar quantizer**

Move the existing sign application, fixed permutations, 1024-wide butterfly order, and forward normalization into `bonsai25_fwht.cuh`; use it from the standalone transform and the fused kernel so both paths share the same arithmetic. Preserve `1/sqrt(1024)` forward scaling.

In `ds4_bonsai25_fwht.cu`, launch one CUDA block per `(row,1024-value transform block)`. Keep transformed values in shared memory, then compute per-32-value absolute maximum, scale, nearest-rounded signed codes, and exact integer sum. Write the established planar Q8 layout, including zero-scale blocks; synchronize between transform and quantization. Reuse MMQ pool allocation and `ds4_ptq1_pt_switch` for the product. Keep finite guarding in the product epilogue.

Validate all tensor pointers, byte ranges, shape products, permutations, sign offset, and launch dimensions before launch. Add the object and modified headers to all relevant Make/CMake prerequisites.

- [ ] **Step 4: Integrate dispatch without weakening fallbacks**

In `qwen4_graph_gemv`, call `ds4_gpu_bonsai25_ptq1_0_fwht_mm_supported` and use the fused entry only for forward PTQ1_0 with supported shape/block. Return failure if a selected fused launch fails; do not retry it and duplicate output. Retain the standalone transform and old product for inverse transforms and unsupported forward shapes. Keep all transient allocations inside the existing MMQ pool and verify output guards on repeated small allocations.

- [ ] **Step 5: Verify native behavior, mutations, and memory safety**

Re-run the three targets from Step 2; expected PASS and two fused-path kernel nodes. Mutate one sign in the independent expected activation and one Q8 rounding rule; confirm the numerical tests fail, then restore them. Run all three binaries under memcheck and require zero errors. Also run `test-bonsai25-host` to confirm standalone host/oracle behavior remains unchanged.

- [ ] **Step 6: Run live parity and the stage benchmark**

Repeat the exact warmup/five-pass off/on benchmark and five-prompt parity procedure from Task 2. Record median/range and compare with both PrismML targets and the Task 2 result. Profile the old transform + quantization versus the fused stage.

If both decode targets are met, record that Task 5 is intentionally skipped and proceed to Task 6. If a gap remains but measured CPU idle is no longer at least **12 ms** in three-draft `ordinary`, stop with the profile and ask the author whether to accept the remaining gap or investigate another measured stage; do not start graphs by default.

- [ ] **Step 7: Commit and export the native stage**

Commit native files with `perf(ds4): fuse Bonsai FWHT and planar Q8 production`. Export with `tools/ds4-export --force`, then commit the patch and evidence with `perf(ds4): export fused Bonsai transform quantization`.

---

### Task 5: Capture Static Qwen3.5 GDN Subgraphs When Justified

**Prerequisite:** Task 4 did not meet both decode targets, and its three-draft `ordinary` profile still shows at least **12 ms** CPU idle. Otherwise do not execute this task.

**Files:**
- Modify: `.ds4/tree/ds4.c` graph key/free support and `qwen4_graph_linear`
- Modify: `.ds4/tree/tests/test_qwen4_kernels.c`
- Export: `tools/patches/series.conf`, `tools/patches/*.patch`
- Document: `docs/reports/bonsai-2-5-27b-validation.md`

**Interfaces:**
- Extract the existing eager body as `static bool qwen4_graph_linear_encode(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_layer_weights *l, uint32_t il, uint32_t T)`.
- The graph key uses island 0, `variant = 35u | (T << 8) | ((uint32_t)no_write_back << 16)`, and stable pointers for `cur_hc`, `after_attn`, `after_ffn`, and `attn_norm`.
- Existing graph states remain authoritative: warm-up returns -1 and runs eager, capture returns 0 and encodes then ends, replay returns 1 and skips encoding, abort reruns eager and kills the dead graph.

- [ ] **Step 1: Add GDN graph correctness tests and a failing production replay check**

Using the existing graph fixture and public GDN front/recurrent/scan APIs, build a six-round graph replay test with changing `mixed` and QKV inputs. Compare each graph result with an eager execution of the same inputs, including `ga/gb`, QKV, gate/output, recurrent hidden state, scan state, and guards.

On the capture round, force an encode refusal with a short weight range, abort, and verify a valid eager retry; verify the dead graph cannot replay and a later capture rebuilds. Change weights in later rounds and assert replay reads the new values. Keep a final replay result to prove the stream is finished before assertions. With `DS4_CUDA_DECODE_GRAPHS=0`, assert the capture path reports unsupported and eager results still pass.

Run the existing real-model live harness with `DS4_CUDA_DECODE_GRAPH_LOG=1` and require at least one `decode graph captured ... island=0` line for a linear GDN layer. This is the RED production-boundary check: before the dispatcher change it reports no such capture.

- [ ] **Step 2: Run the native checks and confirm the production replay check fails**

Run: `tools/ds4-cuda.sh make -C .ds4/tree CUDA_ARCH=sm_86 test-qwen4-kernels`

Expected: the new generic graph-API correctness checks pass; they establish the required behavior but are not the RED proof. The Step 1 live check fails because `qwen4_graph_linear` never requests island-0 GDN capture.

- [ ] **Step 3: Implement the linear subgraph state machine**

Keep F32 current-dense FFN and HC-lane capture unchanged. For eligible Qwen3.5 GDN calls with `T <= 8`, fused GDN, no verify/no-write-back mode, and no scan snapshot dependency, call `ds4_gpu_decode_graph_begin` with the interface key. Run `qwen4_graph_linear_encode` on warm-up and capture, end successful captures, skip encoding on replay, and abort plus rerun eager on encode/end failure. Invalidate and free the new graph in `qwen4_graph_free` before owned tensors are released.

- [ ] **Step 4: Verify native graphs and opt-out**

Re-run the focused target with default graphs and `DS4_CUDA_DECODE_GRAPHS=0`; expected PASS in both configurations. Re-run the Step 1 real-model graph-log check and require island-0 capture with default graphs and no capture with graphs disabled. Run the native target under memcheck with zero errors. Run the full Qwen3.5 quant/recurrent/attention suites to check for graph interactions outside the focused fixture.

- [ ] **Step 5: Run final live parity and graph A/B benchmarks**

Repeat warmup/five-pass parity and throughput runs with graphs enabled and with `DS4_CUDA_DECODE_GRAPHS=0` for both MTP modes. Require identical five-prompt greedy tokens, no truncation, and successful off/on generation. Record median/range, CPU idle, and decode medians against **100.39/176.71 tok/s**. If either target remains unmet, stop with the measured gap for an author decision rather than claiming completion.

- [ ] **Step 6: Commit and export**

Commit native files with `perf(ds4): capture static Qwen GDN decode subgraphs`. Export with `tools/ds4-export --force`, then commit the patch and evidence with `perf(ds4): export Qwen GDN graph capture`.

---

### Task 6: Reconstruct, Review, and Record Final Evidence

**Files:**
- Modify: `docs/reports/bonsai-2-5-27b-validation.md`
- Regenerate: `tools/patches/series.conf`, `tools/patches/*.patch`

**Interfaces:**
- Consumes every native commit, exported patch, live parity log, benchmark summary, and conditional graph decision from Tasks 1-5.
- Produces a downstream head whose reported native tree ID, patch series, and validation evidence agree.

- [ ] **Step 1: Run the complete native regression set**

Run the relevant targets, including `test-bonsai25-host`, `test-bonsai25-cuda`, `test-bonsai25-mtp-cuda`, `test-qwen35-host`, `test-qwen35-oracle`, `test-qwen35-cuda-quant`, `test-qwen35-cuda-recurrent`, `test-qwen35-cuda-attention`, `test-qwen4-kernels`, and `test-cuda-q8-0-gemv`. If Task 5 ran, repeat applicable suites with `DS4_CUDA_DECODE_GRAPHS=0`.

Expected: every target exits 0. Keep logs in ignored scratch storage and record exact commands and heads in the report.

- [ ] **Step 2: Run all portable project gates**

```bash
uv run --frozen prek run --all-files --show-diff-on-failure
bash tests/ds4_tools_test.sh
uv run --frozen pytest tests/e2e/model_free --cov=satyrn_agent --cov-branch --cov-report=term-missing --cov-fail-under=100
```

Expected: all commands exit 0 and coverage remains 100%.

- [ ] **Step 3: Prove downstream reconstruction**

Run `tools/ds4-export --force` and inspect `git -C .ds4/tree diff --exit-code`; expected no source drift. Perform clean reconstruction checks with:

```bash
tools/ds4-check.sh --model qwen35 --build --backend cpu
CUDA_ARCH=sm_86 tools/ds4-check.sh --model qwen35 --build --backend cuda
```

Record native and reconstructed tree IDs and require them to match.

- [ ] **Step 4: Update the validation report**

Document the final per-prompt MTP counters, stage timings, five-prompt parity, benchmark medians/ranges, graph skip/A-B decision, memcheck results, portable gates, reconstruction IDs, and remaining scope limits. Do not claim GPU-independent parity or live DFlash performance.

- [ ] **Step 5: Obtain a fresh adversarial review**

Give a fresh reviewer the spec, this plan, complete downstream/native diffs, commit list, native reconstructed tree IDs, test logs, benchmark summaries, and the exact acceptance targets. Ask it to attack numerical drift, fallback duplication, pool/graph lifetime, stale replay, counter correctness, and unsupported evidence. Resolve Critical/Important/Minor findings through the owning task's RED-GREEN cycle and rerun affected evidence.

- [ ] **Step 6: Commit final downstream evidence**

Run `git diff --check`, stage only the validation report and intended exported patch files, and commit with `docs(ds4): record Bonsai decode parity validation`. Do not push, merge, or mark the issue complete until the author reviews the final evidence and any below-target decision is explicit.
