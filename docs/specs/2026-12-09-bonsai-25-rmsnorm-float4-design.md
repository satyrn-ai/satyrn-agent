# Bonsai 2.5 weighted RMSNorm float4 design

Status: approved 2026-12-09
Author-approved approach: Bonsai-only PrismML-style float4 kernel

## Intent

Reduce issue 59's remaining Bonsai 2.5 27B decode gap by optimizing the
standalone learned-weight RMSNorm used by the dense qwen35-shaped forward
graph. Keep Qwen and every other model family on the existing implementation.
Preserve the existing five-prompt live token and built-in MTP contracts.

The implementation language and location are CUDA C++ in the existing Bonsai
module, `ds4_bonsai25_cuda.cuh`. No new configuration switch or runtime
backend is introduced.

## Measured basis

The baseline is outer `5d216e0de07602a69f47a12f7c5737c8b6e683b6`,
containing native `088b09433217072b945322bbc0e0c7f5a8bc2c9e`, on the pinned
model and RTX 3090 / `sm_86`. The pinned reference is PrismML commit
`41c86f7d6d0ab27c5d0529958d7ee7aa3091309f`.

The final FWHT-stage traces contain one DS4 weighted-RMSNorm kernel,
`rms_norm_weight_kernel<false>`, with 256 threads and 16 registers. It reads
each input once for the sum of squares and again for the weighted output.

| Mode | DS4 launches | DS4 total | DS4 mean | PrismML standalone mean |
| --- | ---: | ---: | ---: | ---: |
| off | 2967 | 31.577252 ms | 10.642822 us | 3.590287 us |
| on, three drafts | 1115 | 11.333020 ms | 10.164143 us | 3.213649 us |

The off DS4 launches all have one row. The on launches have 903 four-row, 135
three-row, 71 one-row, and 6 two-row grids. The PrismML standalone means above
include only `rms_norm_f32<1024, 4, true, true, ...>`, the aligned float4
weighted normalization with 1024 threads and 39 registers. They exclude its
`add_rms_norm_f32` launches and smaller per-head normalization kernels.

The full grouped RMSNorm deficits remain 16.487 ms off and 3.430 ms on.
PrismML fuses residual addition with many on-mode norms, so a standalone
kernel change cannot close that entire grouped deficit. Residual-add fusion
is a separate candidate, not part of this stage.

## Goals

- Add an aligned, register-cached float4 weighted RMSNorm for the Bonsai
  5120-wide, one-through-eight-row decode shapes.
- Dispatch it only for Bonsai in `qwen35_graph_forward_tokens`, including the
  attention norm, FFN norm, and output norm call sites.
- Preserve exact in-place operation and disjoint input/output operation.
- Keep the existing generic weighted RMSNorm interface and implementation
  unchanged for Qwen, unsupported Bonsai shapes, and other model families.
- Match the selected PrismML float4 arithmetic and block-reduction order.
- Require exact five-prompt generated tokens and built-in MTP counters,
  native numerical checks, and fresh uninstrumented benchmarks.
- Export one reviewable patch set with upstream provenance.

## Non-goals and anti-goals

- Do not change the generic `rms_norm_weight_kernel` or its public entry.
- Do not change plain RMSNorm, fused QKV RMSNorm, per-head GDN normalization,
  residual addition, attention, GDN, FWHT, PTQ1_0, or Q4_0 products.
- Do not fuse residual addition with RMSNorm in this stage.
- Do not alter Metal, ROCm, CPU, other model families, or wide-prefill shapes.
- Do not promise bit-identical output to DS4's old scalar reduction. The
  author approved PrismML's float4 reduction order under the numerical and
  exact live-token gates.
- Do not loosen live log-probability bounds, accept token mismatches, add a
  production test knob, or keep a change that does not improve the measured
  uninstrumented decode medians.
- Do not claim full issue 59 parity unless both original decode targets and
  all other acceptance requirements actually pass.

## Approaches

### Selected: Bonsai-only PrismML-style float4 kernel

Add a specialized public native entry in `ds4_bonsai25_cuda.cuh`, declared in
`ds4_gpu.h`, and a small dispatch helper in `ds4.c`. This gives the Bonsai
graph one deep implementation behind the same tensor and model-map inputs as
the generic operation while keeping all other families unchanged.

The change adopts PrismML's float4 reduction order. This is the best measured
performance path and its exact generated-token impact is directly testable
against the pinned live corpus.

### Rejected: generic float4 replacement

Dispatching the aligned kernel from
`ds4_gpu_rms_norm_weight_rows_tensor` would avoid a Bonsai-specific entry and
three graph call-site changes. It would also change numerical behavior for
unrelated models with eligible shapes. The larger regression surface is not
justified for this issue 59 stage.

### Fallback if the selected arithmetic fails: DS4-order register cache

A 256-thread kernel could retain DS4's scalar per-thread and block-reduction
order while caching each input for the output pass. That could preserve old
outputs bit for bit, but it keeps lower parallelism and has an uncertain,
likely smaller benefit. It is not part of the selected implementation. If the
float4 design cannot meet the numerical or exact-token gates, stop and seek
author approval before substituting this approach.

## Interface and dispatch

Add one native entry with the same tensor, model-map, weight-offset, width,
row-count, and epsilon inputs as the generic weighted-rows operation:

```c
int ds4_gpu_bonsai25_rms_norm_weight_rows_tensor(...);
```

Its result has three states:

- `1`: the specialized launch was accepted;
- `0`: the shape, layout, alignment, range, or aliasing is unsupported, and no
  kernel was launched;
- `-1`: the supported specialized launch failed.

A single `qwen35_graph_rms_norm_weight_rows` helper in `ds4.c` calls the
specialized entry only inside the existing CUDA guard and when
`ds4_model_is_bonsai25()` is true. CPU, Metal, and ROCm builds go directly to
the generic entry and gain no new symbol dependency. The helper returns
success for `1`, failure for `-1`, and calls the existing generic entry only
for `0`. A failed specialized launch must never fall back and write the
output twice. Replace the three weighted-RMSNorm calls in
`qwen35_graph_forward_tokens` with this helper. No other call site changes.

The specialized entry supports:

- `n == 5120`;
- `1 <= rows <= 8`;
- non-null tensors and a valid model mapping with complete F32 weights;
- complete input and output buffers with overflow-checked byte counts;
- 16-byte-aligned input, output, and resolved weight pointers;
- exact `out == x` in-place operation or disjoint input/output ranges.

Zero rows, wider prefill batches, other widths, short buffers, invalid weight
ranges, misalignment, and partial overlap return `0` before launch. Unsupported
cases therefore retain the generic behavior rather than becoming new errors.

## Kernel design and arithmetic

Launch one 1024-thread block per row with 32 floats of dynamic shared memory.
A 5120-value row contains 1280 `float4` values. Every thread loads the vector
at `threadIdx.x`; threads below 256 also load the vector at
`threadIdx.x + 1024`. Two `float4` register slots therefore retain the complete
row. PrismML's general dispatch reserves four slots, but its third and fourth
are inactive at this width; omitting them does not change arithmetic.

Load every input vector before any output store. This is required for exact
in-place operation and prevents an output store from changing a later input
load. Apply learned weights from aligned `float4` loads during the output pass.

For each loaded vector, compute the sum of squares in PrismML's fixed order:

```c
__fmaf_rn(w, w,
          __fmaf_rn(z, z,
                    __fmaf_rn(y, y, __fmul_rn(x, x))))
```

Use explicit binary32 intrinsics for the vector sum, per-thread accumulation,
`sum / 5120`, epsilon addition, and output multiplies. Compute the output as
`(scale * x) * weight`, matching the selected reference rather than introducing
a new FMA contraction.

Reproduce PrismML's 1024-thread block reduction: XOR warp shuffles with offsets
16 through 1, one shared partial per warp, then the same shuffle reduction over
the 32 warp partials. Use `rsqrtf` for the row scale. Every thread receives the
reduced sum before writing its one or two output vectors.

Do not add non-finite sanitization to this kernel. Its NaN and infinity behavior
must remain explicit in tests, and the existing downstream finite guards stay
where they are.

## Correctness verification

Write focused failing native tests before the implementation. Call the public
Bonsai entry through the same interface used by production and compare with
independent host calculations, not production helper output.

Cover:

- widths and row counts `5120 x 1, 2, 3, 4, 8`;
- out-of-place and exact in-place operation;
- all-zero input rows, negative and mixed-magnitude values, learned weights,
  and values near cancellation;
- explicit host emulation of the approved float4/FMA/reduction order;
- an independent double-precision weighted RMSNorm bound, using the existing
  scale-aware `1e-5` Bonsai numerical convention unless measured evidence
  justifies a tighter bound;
- NaN and infinity propagation without sanitization;
- output guard bytes and repeated calls with changed inputs;
- every unsupported case above, proving refusal before output modification and
  generic fallback at the dispatch seam;
- Qwen dispatch remaining on the generic entry.

Include discriminating mutations during test development: reorder a float4
sum, omit the second vector for threads below 256, store before all input
loads, or change the final warp reduction. At least one focused check must
fail for each applicable mutation. Do not retain test-only production hooks.

Run `test-bonsai25`, `test-qwen35-cuda-quant`,
`test-qwen35-cuda-recurrent`, `test-qwen35-cuda-attention`, the host and graph
oracle gates, and `compute-sanitizer --tool memcheck` on
`tests/test_bonsai25_cuda`. Run the five-prompt live corpus with MTP off and
three drafts at `p_min=0`; require exact tokens, existing log-probability
bounds, and unchanged built-in counters. Run ordinary calls with CUDA graphs
both enabled and disabled.

## Performance and acceptance gates

Record a synthetic public-entry benchmark for rows 1, 2, 4, and 8 before and
after the change. Use the same pointers, input data, iteration counts, and
warmup. It is diagnostic, not a substitute for live measurements.

Capture fresh ordinary-decode CUPTI traces with MTP off and three drafts.
Require the specialized kernel to serve every eligible Bonsai weighted norm
and the generic kernel to serve no eligible call. Compare its mean with the
pinned PrismML standalone means, 3.590287 us off and 3.213649 us on. A strict
kernel-parity claim requires both means to be no slower. If the strict gate is
red, report it rather than substituting the grouped means or add-fused kernels.

Run one warmup plus five measured executions per mode for each of the five
prompts. Require an improvement over the recorded ordinary-prompt decode
medians of 75.945 and 138.809 tokens/s and report every prompt's median and
range. Also retain the original 100.39 and 176.71 tokens/s issue targets; this
stage does not redefine them. Do not use CUPTI or synthetic rates as benchmark
samples.

Keep the change only when numerical correctness, exact tokens and counters,
memcheck, and the uninstrumented median-improvement requirements pass. Report
the remaining RMSNorm group deficit, including the separately fused reference
add/norm work, and the remaining full decode gaps.

## Patch export and provenance

Export the native change as patch `0048` with a focused description. Its
metadata must include `Reference`, `Upstream`,
`Native-change: ds4_bonsai25_cuda.cuh,ds4.c,ds4_gpu.h,Makefile,tests/test_bonsai25_cuda.c,tests/test_bonsai25_rms_norm_dispatch.c`,
`Retire-when`, and `Carried-commits`. Keep the CUPTI comparison script and
synthetic harness as evidence under `.superpowers/sdd/`, not exported native
production files. Cite PrismML commit
`41c86f7d6d0ab27c5d0529958d7ee7aa3091309f` and the specific
`ggml/src/ggml-cuda/norm.cu` and `common.cuh` arithmetic used.

Require repeated export to be byte-idempotent and `ds4-check --model qwen35`
to pass. Rebuild and test a pristine reconstructed CPU tree and `sm_86` CUDA
tree. Run the complete static gate, portable shell suite, and model-free Python
suite. Update `docs/reports/bonsai-2-5-27b-validation.md` with evidence and a
stop decision. Do not open, merge, or retarget a pull request without separate
author approval.

## Builder calls

The one-entry tri-state interface avoids duplicating support-query and launch
validation. Two register vectors are sufficient for the fixed 5120 width and
preserve the active reference arithmetic. The existing scale-aware `1e-5`
native comparison convention is the initial numerical bound; it does not
replace or relax the stricter exact live-token gate.
