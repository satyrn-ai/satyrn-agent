# Bonsai 2.5 Metal prefill throughput Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make Bonsai 2.5 27B prefill on Metal fast enough to drive interactively, without changing any recorded result.

**Architecture:** Add Q2_0 and PQ2_0 block dequantization and instantiate the existing generic `kernel_mul_mm` tiled GEMM template, then route prefill batches (`n_tok > 8`) to it while decode and short verification keep the current GEMV kernel. Ship as one patch appended to `patches/qwen35/`.

**Tech Stack:** Metal Shading Language, Objective-C dispatch (`ds4_metal.m`), C99 native tests, `make`, `tools/ds4-sync.sh`, `tools/ds4-export.sh`.

**Spec:** `docs/specs/2026-12-05-bonsai-2-5-27b-metal-prefill-design.md`

*Historical pre-stack numbering: `0031`-`0033` are `0087`-`0089` in the
current series; the removed `0034` fp16 experiment was replaced by shared
validation in `0090`. Patch `0089` makes the coefficient kernel the decode
default; the earlier scalar kernel remains available through
`DS4_BONSAI25_COEFF_OFF=1`.*

## Global Constraints

- Work in branch `feat/bonsai-2-5-27b-metal-perf`, based on `8c512e3`. Never modify PR #49's or PR #51's existing commits.
- All native source lives in the generated `.ds4/tree`; edit it there, then deliver through one new patch `0031-Tile-the-Bonsai-Q2_0-and-PQ2_0-Metal-prefill.patch` exported by `tools/ds4-export.sh`.
- CUDA sources and all recorded reference values stay byte-identical.
- `n_tok <= 8` (decode, two/three-row verification) must keep using `kernel_bonsai25_q2_0`.
- PTQ1_0 remains refused on Metal.
- Never loosen an existing numeric tolerance or recorded token expectation to make a gate pass.
- Metal requires SDK 15 as the primary build; keep `MTLLanguageVersion` selection unchanged.
- Build the library with `devenv shell -- uv run --frozen bash tools/ds4-check.sh --model qwen35 --build --backend metal`.
- The model is `~/models/Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf`; the host has 16 GiB, so only one real-model process may run at a time.

## Review Focus

- A dequantize mismatch between the new tile path and the scalar kernel: both must produce the same selected tokens on the recorded references. Pinned by Task 1's oracle test over both paths.
- PQ2_0 group-128 block size and byte layout: getting 34 bytes/128 values wrong silently reads the wrong scales. Pinned by Task 1's PQ2_0 oracle case at K=128, 5120, 17408.
- Non-multiple-of-8 token counts and non-multiple-of-32 dimensions: tile kernels compute padding rows/columns that must be ignored, not written. Pinned by Task 1 at T=9/31/32/33, with T=1..8 kept on the scalar path and by Task 2's refusal of unsupported shapes.
- Overflow and short buffers: `T*K`, `T*M`, and weight byte counts must refuse before dispatch. Pinned by Task 1's refusal cases mirroring `check_pq2_refusals` (`tests/test_bonsai25_metal.c:364-390`).
- Decode regression: `n_tok <= 8` must not silently switch kernels. Pinned by Task 1's tiled entry points refusing `T <= 8` and Task 2's real-model MTP run.
- PTQ1_0 stays refused on Metal: no new Metal entry accepts type 143 and the CUDA-only PTQ1_0 tests are untouched. Recorded explicitly in Task 1 Step 1; no Metal PTQ1_0 test exists today.

---

### Task 1: Q2_0/PQ2_0 tiled kernels with a reference oracle

**Files:**
- Modify: `.ds4/tree/metal/bonsai25.metal`
- Modify: `.ds4/tree/ds4_metal.m` (add `ds4_gpu_bonsai25_q2_0_tiled_tensor` / `ds4_gpu_bonsai25_pq2_0_tiled_tensor` dispatchers using `ds4_gpu_get_mul_mm_pipeline`)
- Modify: `.ds4/tree/ds4_gpu.h` (declarations)
- Test: `.ds4/tree/tests/test_bonsai25_metal.c`

**Interfaces:**
- Consumes: `kernel_mul_mm` template at `.ds4/tree/metal/dense.metal:2515`, the GLM-5.3 BF16 instantiation precedent at `.ds4/tree/metal/glm53_bf16.metal:132-144`, `ds4_gpu_get_mul_mm_pipeline(name, bc_inp, bc_out)`.
- Produces: `int ds4_gpu_bonsai25_q2_0_tiled_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, const void *map, uint64_t size, uint64_t off, uint32_t T, uint32_t K, uint32_t M)` and the matching `ds4_gpu_bonsai25_pq2_0_tiled_tensor`. Both return 1 on dispatch, 0 on unsupported input. Both use block element counts 64 and 128 and block byte counts 18 and 34.

- [ ] **Step 1: Add a failing oracle test that exercises the tiled entry points**

In `tests/test_bonsai25_metal.c`, add `check_q2_tiled` and `check_pq2_tiled`.

`check_pq2_tiled` reuses the existing `check_pq2_product` helper (which already covers `T` in {1, 2, 4, 8, 31, 32, 33} and `K` in {128, 5120, 17408}, `tests/test_bonsai25_metal.c:392-401`) but calls the new tiled entry point.

`check_q2_tiled` must NOT reuse `check_q2_graph`, which hard-codes `cols = 1024` and whose Hadamard transform would need more than Metal's 32 KB threadgroup memory at larger widths. Give it its own oracle: decode the weights with the existing `decode_q2` helper (`tests/test_bonsai25_metal.c:204`) and compute `want[t][r] = sum_k decode_q2(weight[r][k]) * x[t][k]` in double precision, then compare against the tiled entry point at `cols = 1024` plus one standalone large-K product that does not run the transform. Use the existing 2e-4 / 3e-4 relative-to-max tolerances; if the chosen precision does not meet them, change precision, never the tolerance.

Call both from `main` AFTER `check_pq2_products()`, because the shared weight map is created lazily inside `check_q2_graph` (`tests/test_bonsai25_metal.c:225`).

Add refusal cases mirroring `check_pq2_refusals` (`:355-381`) for both tiled entries: null out/x/map, zero T/K/M, short buffers, overflowing offset and shape, `K % block != 0`, and refusal of `T <= 8` so the routing seam is itself testable.

Record in the test file comment that no Metal Bonsai entry accepts PTQ1_0 (type 143) and that the CUDA-only PTQ1_0 cases are unchanged.

- [ ] **Step 2: Run the test to verify it fails**

Run: `cd .ds4/tree && devenv shell -- make tests/test_bonsai25_metal` from the repo root
Expected: compile/link failure naming the missing `ds4_gpu_bonsai25_q2_0_tiled_tensor`.

- [ ] **Step 3: Implement the block types, dequantize functions and instantiations**

Add `bonsai25_q2_0_block64` (2-byte fp16 scale plus 16 packed 2-bit bytes) and `bonsai25_pq2_0_block128` (34 bytes) plus `bonsai25_dequantize_q2_0` / `bonsai25_dequantize_pq2_0` with the template's signature `(device const block_q *, short il, thread S0_4x4 &)` writing 16 values per call. Decode exactly as `kernel_bonsai25_q2_0` does today: `q = (block[2 + (j >> 2)] >> (2 * (j & 3))) & 3`, value `(q - 1) * scale`. Group `il` covers bytes `2 + 4*il .. 2 + 4*il + 3`.

Keep the scale read byte-wise (`block[0] | block[1] << 8` then `as_type<half>`), as the current kernel does: the weight buffer is bound at an arbitrary `inner` offset, so a `half d` struct member would introduce a 2-byte alignment requirement the existing decode deliberately avoids.

Instantiate `kernel_mul_mm` with `nl = 4` for Q2_0 (64 values per block) and `nl = 8` for PQ2_0 (128), following the template's "each block_q contains 16*nl weights" rule (`metal/dense.metal:2513`) and the existing q8_0/q4_K instantiations (`:2931-2933`).

Pin the element types: `simdgroup_multiply_accumulate` needs matching operand types, so the choices are all-half or all-float. Start with all-float, mirroring `kernel_mul_mm_f32_f32_full` (`metal/dense.metal:2929`), because the scalar kernel never rounds `x` and the frozen tolerances are relative-to-max. If all-float is too slow, half may be tried, but a failure of the oracle must be answered by reverting to float, not by changing a tolerance.

Write the dispatchers by copying `ds4_gpu_glm53_matmul_bf16` (`ds4_metal.m:46886-46932`), NOT the existing Bonsai wrapper, because `kernel_mul_mm` has a different launch contract:
- buffer order is weights@1, x@2, out@3 (the template's parameter order is `args, src0, src1, dst`), not the Bonsai wrapper's out/x/weights order;
- resolve the pipeline with `ds4_gpu_get_mul_mm_pipeline(name, bc_inp, bc_out)`, which sets the function constants; `ds4_gpu_bonsai25_dispatch` cannot be reused because it resolves by name without them;
- `bc_inp = (K % 32) != 0`, `bc_out = (M % 64) != 0 || (T % 32) != 0`;
- pass the threadgroup memory length the template requires (12288 bytes for float S0, as the existing float call sites do), never 0;
- grid `((T+31)/32, (M+63)/64, 1)` at 128 threads per threadgroup.

Keep the same overflow and short-buffer checks as the existing `ds4_gpu_bonsai25_q2x_0_mm_tensor`, and refuse `T <= 8`.

`bonsai25.metal` needs no include for the template: the Metal library is one translation unit concatenated in `ds4_gpu_full_source()` with `metal/dense.metal` before `metal/bonsai25.metal` (`ds4_metal.m:4801` vs `4823`), which is how the GLM-5.3 BF16 instantiation already works.

- [ ] **Step 4: Run the test to verify it passes**

Run: `cd .ds4/tree && devenv shell -- make test-bonsai25-metal` from the repo root
Expected: PASS, including the pre-existing scalar checks.

- [ ] **Step 5: Commit the working state**

```bash
cd .ds4/tree && git add -A && git commit -m "Tile the Bonsai Q2_0 and PQ2_0 Metal prefill kernels"
```

### Task 2: Route prefill batches and export the patch

**Files:**
- Modify: `.ds4/tree/ds4.c` (`qwen4_gemv_rows`, around `ds4.c:61044-61060`)
- Test: `.ds4/tree/tests/test_bonsai25_metal.c`
- Create: `patches/qwen35/0031-Tile-the-Bonsai-Q2_0-and-PQ2_0-Metal-prefill.patch`

**Interfaces:**
- Consumes: the `*_tiled_tensor` functions from Task 1.
- Produces: in `qwen4_gemv_rows`, Q2_0 and PQ2_0 dispatch to the tiled entry point when `n_tok > 8`, and to the existing `ds4_gpu_bonsai25_q2_0_mm_tensor`/`ds4_gpu_bonsai25_pq2_0_mm_tensor` otherwise.

- [ ] **Step 1: Note why no host-level dispatch test is possible**

`qwen4_gemv_rows` is file-`static` and takes internal `ds4_model`/`ds4_tensor` types, while `tests/test_bonsai25_metal.c` includes only `bonsai25_test.h` and `../ds4_gpu.h` and links `CORE_OBJS`. It therefore cannot call `qwen4_gemv_rows` at all, and a pure numerical comparison at `T=9` cannot fail even before routing exists because the scalar kernel is also correct. The routing gate is the Task 1 refusal of `T <= 8` plus the real-model run in Step 4. Record this reasoning in the commit message instead of writing an unfailable test.

- [ ] **Step 2: Verify the routed tree compiles before routing exists**

Run: `cd .ds4/tree && devenv shell -- make test-bonsai25-metal` from the repo root
Expected: PASS with Task 1's tests, since the tiled entries are not yet called from the graph.

- [ ] **Step 3: Implement the routing and the input guards**

In the `switch (w->type)` of `qwen4_gemv_rows`, branch Q2_0/PQ2_0 on `n_tok > 8` to the tiled entry points, falling back to the existing dispatchers when the tiled entry refuses (returns 0). Do not touch the CUDA paths.

- [ ] **Step 4: Run the full native gate**

Run from the repo root:
```bash
devenv shell -- bash -c 'cd .ds4/tree && make test-bonsai25-metal test-bonsai25-mtp-metal'
```
Expected: both pass. `test-bonsai25-mtp-metal` needs `BONSAI25_MTP_MODEL="$HOME/models/Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf"` and takes roughly 8 minutes; let it finish.

- [ ] **Step 5: Reconstruct and export the patch**

Run from the repo root:
```bash
devenv shell -- uv run --frozen bash tools/ds4-export.sh
devenv shell -- uv run --frozen bash tools/ds4-sync.sh --model qwen35
```
Expected: `patches/qwen35/0031-...patch` exists and `ds4-sync` reconstructs a tree identical to the working one. Commit the exported patch to the outer branch with message `feat(bonsai): tile Q2_0/PQ2_0 Metal prefill`.

### Task 3: Measure before and after on both hosts

**Files:**
- Modify: `docs/reports/bonsai-2-5-27b-validation.md` (append section 26; section 25 already exists at line 3877)

**Interfaces:**
- Consumes: the reconstructed library at `~/.ds4py/lib/libds4.dylib`.

- [ ] **Step 1: Record the before numbers**

Measure with a fresh process, on the M6 at `ctx=8192`: model load seconds, prompt tokens, time to first token, tokens generated, total round seconds for a 122-token prompt with `max_tokens=8`. Compute both prefill tokens/s (prompt tokens / time to first token) and decode tokens/s (tokens generated / (total round seconds - time to first token)) and print both. Save the script and its output under `~/work/bonsai25-metal-evidence/perf/`.

- [ ] **Step 2: Record the after numbers**

Repeat the identical measurement after `tools/ds4-check.sh --model qwen35 --build --backend metal` installs the new library. Also run the pinned live harness once:
Run from the repo root, since `make test-bonsai25-live` both builds the binary and exports the model/reference variables:
```bash
devenv shell -- bash -c 'cd .ds4/tree && BONSAI25_MODEL="$HOME/models/Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf" BONSAI25_MTP_MODE=auto BONSAI25_REFERENCE="$PWD/../../tests/e2e/bonsai25/reference.json" make test-bonsai25-live'
```
Expected: zero token mismatches, deltas inside the recorded tolerance. This run takes on the order of ten minutes on the M6; let it finish.

- [ ] **Step 3: Record the Mac Studio comparison**

On `ssh studio`, in `~/work/satyrn-agent-bonsai25-metal`, pull the branch, rebuild and repeat the same measurement if the Bonsai model is present; otherwise record that the Studio measurement is blocked on the model being copied.

- [ ] **Step 4: Write the report section**

Append section 26 to `docs/reports/bonsai-2-5-27b-validation.md` with both hosts' before/after prefill and decode numbers, the commands used, and an explicit statement that these are informational and not a performance gate. Commit with message `docs: record Bonsai Metal prefill throughput`.

### Task 4: Publish as a stacked draft PR

**Files:**
- Create: branch `feat/bonsai-2-5-27b-metal-perf` on `origin`

- [ ] **Step 1: Push and open the draft PR**

```bash
git push -u origin feat/bonsai-2-5-27b-metal-perf
nix shell nixpkgs#gh -c gh pr create --draft --base feat/bonsai-2-5-27b-metal --head feat/bonsai-2-5-27b-metal-perf --title "Bonsai Metal: tile Q2_0/PQ2_0 prefill" --body-file <body file>
```
The body states that it is stacked on #51, that only prefill routing changes, and lists the measured numbers.
