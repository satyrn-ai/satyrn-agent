# Qwen4 M4 Max Q6_K dense prefetch design

## Intent

Improve the remaining Q6_K dense decode path enough to establish a robust 2048
win over llama.cpp. The current 50-step profile assigns about 1.98 ms/token to
`kernel_qwen35_q6_K_matmul_f32`, including the 1.10 ms output head and other
Q6_K projections. The kernel currently requests one superblock per lane at a
time.

**Status:** Rejected after exact implementation and repeated profiles. PF2 was about 5.6% slower than PF1 at both contexts (2082.84 versus 1971.19 µs at 2048; 2102.83 versus 1987.94 µs at 8192). The implementation was removed before publication and no default changed. Raw evidence is in `$E/performance/q6k-dense-prefetch/profile-summary.json`.

## Approaches

1. **Two-superblock prefetch with the existing arithmetic (recommended).** Load
   two independent blocks' ql/qh/scales/d and activations before replaying the
   current four-part dot expression in its original order. PF1 remains the
   baseline. PF2 is the candidate. This targets memory latency without changing
   the factored scale computation or reduction.
2. **Packed dequantization with a new arithmetic expression.** Deferred. It can
   change rounding and requires a separate numerical design.
3. **More simdgroups or rows per group.** Deferred after Q4_K/mid geometry
   experiments showed no free win. PF2 changes in-flight memory requests rather
   than geometry.

## Selected design

Add a separate `kernel_qwen35_q6_K_matmul_f32_pf2` instead of editing the
baseline kernel's code generation. Both use the current two-simdgroup/two-row
geometry. For each pair of blocks owned by a lane, preload all weight and input
values, then run the existing `part[0..3]` and `sums[r]` operations in the same
sequence. The final odd block retains the current one-block body.

A Qwen4-specific host wrapper keeps generic callers at PF1:

```c
int ds4_gpu_qwen4_q6k_dense_enabled(uint32_t in_dim, uint32_t out_dim,
                                    uint32_t n_tokens);
int ds4_gpu_qwen4_q6k_dense_gemv_tensor(
    ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
    const void *model_map, uint64_t model_size, uint64_t weight_offset,
    uint64_t row_bytes, uint32_t in_dim, uint32_t out_dim, uint32_t n_tokens);
```

Admission requires `in_dim % 256 == 0`, nonzero dimensions, and T=1/2/3. The
no-override default is further restricted to the stock 35B Q6_K shape set
`(2048,8192),(2048,4096),(2048,512),(2048,248320)`. Explicit enable permits
other aligned shapes for independent/ragged tests, but other Qwen4-family
models never take the promoted default. The initial default is off. `DS4_QWEN4_Q6K_DENSE=0|1` controls the wrapper and
`DS4_QWEN4_Q6K_DENSE_PF=1|2` selects the candidate kernel, initially PF2 when
the wrapper is explicitly enabled. Invalid PF values snap to 2. On promotion the
wrapper default becomes M4-Max-only and explicit zero restores PF1. CUDA, ROCm,
prefill, other models, and the generic host function remain unchanged.

The Q4_K arm in `qwen4_gemv_rows()` stays separate. The Q6_K arm tries this
wrapper for both direct and graph decode calls; verify-mode keeps its existing
bypass. An enabled dispatch assigns its result to the existing `rc` and breaks,
preserving the tensor-named failure diagnostic rather than computing twice.

## Numerical gates

Add isolated tests with stock and ragged shapes for T=1/2/3. Include `(768,257)`
so PF2 pairs coincide with a partial final row, and pad the weight allocation
through the last read:

- independent double references from the dequantized Q6_K weights;
- byte-exact output against the generic PF1 kernel for PF1/PF2;
- full output sentinel checks and ragged rows with padded weight storage;
- enable/disable, invalid shapes, invalid PF snapping, and non-Apple zero
  fallback for dispatch/admission (the non-Apple PF accessor returns 2);
- registration in both isolated and default native suites;
- fixed full-model autoregressive comparison with all 248,320 logits
  byte-identical, identical token IDs, argmax 4105, KL 0, and maximum difference
  0.

Actual timeline `tpt` and grid must prove the PF2 dispatch. Accessor assertions
alone are insufficient. Repeat the equality gate at the actual promoted default.

## Performance gates

Profile ten decode steps three times per arm at 2048 and 8192. Record total and
per-grid timing, especially the output-head grid `62080x1x1`, with zero unknown
stage time and reconciliation below 0.02%. Then run seven interleaved
fresh-process ABBA pairs at both contexts with 128 generated tokens and no
profiling environment. Promote only with at least 1% median improvement and 6/7
pair wins at each context. Keep outliers and do not promote from encoder timing
alone.

After promotion, run fresh interleaved llama.cpp comparisons and claim robust
2048 superiority only from the pair distribution. The 1% end-to-end threshold
implies roughly 7–11% on the target kernel, with a larger relative win needed
at 8192. Complete all native/static/
shell/Python gates, ds4-eval/regrade, independent reviews, and the draft PR
review loop. Keep the approved backend-aware parity policy and external-MTP
limitations explicit.
