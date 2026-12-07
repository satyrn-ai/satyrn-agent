# Qwen4 M4 Max Q4_K dense GEMV geometry design

## Intent

Improve stock Qwen4-35B decode enough to establish a robust 2048-token win over
pinned llama.cpp without changing arithmetic or other models' dispatch. The
current profile assigns about 1.94 ms/token to
`kernel_mul_mv_q4_K_dense_f32`, so it is the next measured target.

**Status:** Rejected after implementation and repeated profiling. NSG=4 and NSG=8 did not improve the Q4_K dense total; the uncommitted candidate was removed before publication and no default changed. Raw evidence is in `$E/performance/q4k-dense-geometry/variant-summary.json`.

## Approaches

1. **Dedicated Qwen4 wrapper around the existing classic kernel (recommended).**
   Reuse the current shader and vary only simdgroups per threadgroup. NSG=2 is
   the existing geometry; NSG=4 and NSG=8 are candidates. Row-to-lane mapping,
   dequantization, accumulation, and simd reduction remain unchanged.
2. **New dense word-load kernel.** This could reduce load overhead, but it must
   reproduce the classic kernel's factored integer-dot expression rather than
   the different MoE row-dot expression. It is a larger numerical and structural
   project and is deferred unless geometry tuning fails.
3. **Change the shared generic host default.** Rejected because the generic
   entry point also serves non-Qwen4 models, whose performance is outside this
   scope.

## Selected design

Factor both existing classic Q4_K host call sites into a static helper that takes
an explicit NSG value. Keep the ordinary generic and k-slice callers at the
canonical value NSG=2, exposed as `ds4_gpu_q4k_classic_nsg()` and asserted by the
test. Add a Qwen4-specific public wrapper that binds the stock weight/tensor
views and calls the same helper with a candidate NSG. Split the Q4_K arm from
Q4_0 inside `qwen4_gemv_rows()` and try the wrapper there, covering both direct
and graph decode projections. Verify-mode rows retain their existing bypass.

Proposed interfaces:

```c
uint32_t ds4_gpu_q4k_classic_nsg(void);
uint32_t ds4_gpu_qwen4_q4k_dense_nsg(void);
int ds4_gpu_qwen4_q4k_dense_enabled(uint32_t in_dim, uint32_t out_dim,
                                    uint32_t n_tokens);
int ds4_gpu_qwen4_q4k_dense_gemv_tensor(
    ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
    const void *model_map, uint64_t model_size, uint64_t weight_offset,
    uint64_t row_bytes, uint32_t in_dim, uint32_t out_dim, uint32_t n_tokens);
```

The non-Apple inline fallback returns zero. Admission requires Q4_K at the call
site, `n_tokens <= 3`, and `in_dim % 256 == 0`; tests cover the actual stock
projection shapes. The initial no-override default is off. Environment controls:

- `DS4_QWEN4_Q4K_DENSE=0|1`: disable or enable the candidate;
- `DS4_QWEN4_Q4K_DENSE_NSG=2|4|8`: candidate geometry, initially NSG=4;
  unsupported values snap to 4 rather than creating unmeasured threadgroups.

On promotion, the no-override enable default becomes
`ds4_gpu_device_is_m4_max()` and the measured best NSG becomes the default.
Explicit zero and NSG=2 retain rollback/A-B paths. CUDA, ROCm, prefill tiles,
other models, and generic host geometry remain unchanged.

## Numerical gates

The candidate uses the same shader as the baseline. Tests must nevertheless
prove each configuration rather than infer equivalence:

- independent double references at stock and ragged shapes for T=1/2/3;
- byte-exact output against the existing generic classic path for NSG=2/4/8;
- output sentinels around every token window and ragged output rows, with the
  weight arena padded through the last threadgroup's guarded-store but unguarded
  row reads;
- forced enable/disable and non-Apple fallback;
- fixed full-model autoregressive comparison with all 248,320 logits
  byte-identical, identical token IDs, argmax 4105, KL 0, and maximum difference
  0.

A test that merely relabels an ignored environment variable is invalid. Add a
canonical NSG accessor or direct dispatch check so RED proves the requested
variant does not exist before implementation.

## Performance gates

Profile ten decode steps three times per variant and compare medians. Encoder
records must show the actual `tpt = 32 x NSG x 1`; accessor assertions alone do
not prove dispatch. Record per-grid `tg` deltas, including any small grid that
regresses. Then run seven interleaved fresh-process ABBA pairs at 2048 and 8192
with 128 generated tokens and `gen_steady_tps` as the authority. Production arms
must unset timeline/timing/flush instrumentation. Promote only if both contexts
improve the median by at least 1% and the candidate wins at least 6/7 pairs at
each context. Otherwise retain NSG=2 and leave the candidate out of the
delivered defaults. Repeat the full-model equality gate at the actual promoted
NSG.

After promotion, run fresh pinned llama.cpp comparisons. Claim robust 2048
superiority only when the raw interleaved pair distribution supports it; a
median alone is insufficient. Preserve all prior parity and external-MTP
limitations under the separately approved backend-aware correctness policy.
