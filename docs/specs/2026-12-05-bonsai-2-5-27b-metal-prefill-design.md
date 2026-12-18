# Bonsai 2.5 27B Metal prefill throughput

| | |
| --- | --- |
| Date | 2026-12-05 |
| Status | Proposed, awaiting approval |
| Scope | Metal Q2_0/PQ2_0 prefill only; CUDA and all recorded numerical values unchanged |
| Stacked on | `feat/bonsai-2-5-27b-metal` at `8c512e3` (PR #51) |

*Historical pre-stack numbering: `0031`-`0033` are `0114`-`0116` in the
current series; the removed `0034` fp16 experiment was replaced by shared
validation in `0117`. Patch `0116` makes the coefficient kernel the decode
default; the earlier scalar kernel remains available through
`DS4_BONSAI25_COEFF_OFF`.*

## 1. Intent

Bonsai 2.5 27B on the M6 Mac mini is correct but too slow to drive through the
agent. Measured on that host at `ctx=8192`: model load 109.5 s cold, a
122-token prompt took 113.46 s to its first token (1.08 prefill tokens/s), and
decode ran at 3.55 tokens/s. The engine works; the interactive harness does
not finish its first round in a reasonable time because the system prompt is
far larger than 122 tokens.

The goal is to make prefill usable without changing any result the recorded
gates assert.

## 2. Root cause

The host already batches the prompt: `ds4_session_sync_internal` calls
`qwen4_graph_forward_tokens(..., chunk, ...)` once per prefill chunk of up to
2048 tokens (`ds4.c:63687-63692`, `ds4.c:80893`). Nothing loops one token at a time.

The bottleneck is the kernel those batches reach. `qwen4_gemv_rows` routes
Q2_0 and PQ2_0 straight to `ds4_gpu_bonsai25_q2_0_mm_tensor` /
`ds4_gpu_bonsai25_pq2_0_mm_tensor` in its terminal type switch
(`ds4.c:61491-61512`), bypassing every batched path. The dense-mm branch above
it admits only F32 and F16 (`ds4.c:61018-61023`); the Q8 batch branch admits
only Q8_0 (`ds4.c:61029-61031`). `ds4_gpu_qwen4_dense_mm_tensor` itself rejects
weight types outside `{f32, f16, q8_0}` (`ds4_metal.m:48906`), and
`qwen4_expert_row_bytes` has no row-bytes entry for either Bonsai type
(`ds4_metal.m:48879-48890`).

The one Bonsai product kernel, `kernel_bonsai25_q2_0`
(`metal/bonsai25.metal:144-176`), gives each threadgroup 4 output rows and 8
token columns, walks K with 32 lanes, and accumulates eight independent scalar
FP32 dots (`acc[8]`). It is a batched GEMV: no simdgroup matrix operation and
no 32-token weight reuse. Decode uses the same kernel with a one-token group,
so prefill stays in the decode regime.

## 3. Approaches considered

**A. Add a T>8 K-parallel variant, mirroring CUDA's `q2_0_mm`.** One row per
block with 128 threads on K instead of 32 lanes. Smallest diff: only
`metal/bonsai25.metal` and the dispatch grid change, `ds4.c` untouched. It keeps
the eight-token scalar accumulator pattern, so it widens K parallelism without
removing the per-token structure.

**B. Instantiate the generic `kernel_mul_mm` template for Q2_0/PQ2_0
(chosen).** The template (`metal/dense.metal:2515`) takes a block type and a
dequantize function and is already instantiated for F16, F32, Q4_0, Q4_K, Q8_0,
Q6_K and, for GLM-5.3, BF16 (`metal/glm53_bf16.metal:131-140`). Adding Q2_0 and
PQ2_0 block/dequantize definitions gives 32-token weight reuse and simdgroup
8x8 matrix operations, which is what actually leaves the per-token GEMV
regime. No PR #50 code is needed.

**C. Extend the hand-tuned `kernel_qwen4_dense_mm` with new weight-type
codes.** Same arithmetic payoff as B, but it means editing the tuned qwen35
kernel, its staging helpers, `qwen4_expert_row_bytes`, the rejection list and
the k-split scratch plumbing. More code for no extra benefit.

B is the smallest change that removes the per-token prefill structure.

## 4. Design

Add a Q2_0 block (18 bytes per 64 values: a 2-byte fp16 scale plus 16 packed
2-bit bytes) and a PQ2_0 block (34 bytes per 128 values) with dequantize
functions matching the existing scalar decode in `kernel_bonsai25_q2_0`, then
instantiate `kernel_mul_mm` for both. Route prefill batches with `n_tok > 8`
through the tiled kernels and keep the existing kernel for `n_tok <= 8`, so
decode and two/three-row verification keep their recorded numerics.

Delivered as one new patch in `patches/qwen35/` after `0030`, then
`tools/ds4-sync.sh` reconstructs the native tree.

## 5. Constraints and non-goals

- CUDA sources and every recorded CUDA reference value stay untouched.
- Decode and built-in MTP numerics for `n_tok <= 8` keep the existing kernel.
- PTQ1_0 stays refused on Metal.
- Performance is reported, never asserted: the gates assert correctness, not
  tokens per second.
- The existing frozen tolerance identities stay. Deltas are measured against
  the recorded references rather than loosened.

## 6. Validation

Re-run `tests/test_bonsai25_metal.c` (which compares against the
double-precision reference in `tests/test_bonsai25_host.c`) and
`make test-bonsai25-metal`. Measure prefill and decode tokens/s on the M6 at
`ctx=8192` for the same 122-token prompt and on the Mac Studio, before and
after, with fresh processes. The live harness
`BONSAI25_REFERENCE=tests/e2e/bonsai25/reference.json ./tests/test_bonsai25_live`
must still report zero token mismatches and accepted deltas.

## 7. Builder discretion

Choice of `kernel_mul_mm` template parameters (half vs float simdgroup
matrices, `nl`, the n32/n64/n128 variants) and of grid geometry is the
builder's, as long as the oracle and live gates above hold.
