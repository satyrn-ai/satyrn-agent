# Bonsai 2.5 fused GDN convolution and prep design

Status: rejected at the standalone performance gate; native experiment reverted; no export.

## Intent

Reduce the remaining Bonsai 2.5 GDN/convolution deficit by combining the
depthwise convolution and GDN preparation in one CUDA kernel. The change must
preserve DS4's arithmetic order and state semantics, not import PrismML's
numerics. It covers the ordinary decode front and the built-in-MTP verify
front; recurrent scan, output normalization, and commit replay stay unchanged.

## Measured problem

After split-key attention, the latest comparable grouped basis leaves
GDN/convolution deficits of `8.585 ms` with MTP off and `7.750 ms` with three
drafts. The current `ordinary` traces isolate these per-layer means:

| Path | DS4 convolution | DS4 prep | DS4 total | PrismML fused conv | Limit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary one-row decode | 3.234326 µs | 3.544110 µs | **6.778436 µs** | 2.865509 µs | **2.866 µs** |
| Four-row verify | 4.528443 µs | 2.615661 µs | **7.144104 µs** | 3.422676 µs | **3.423 µs** |

PrismML's `ssm_conv_gdn_fused_f32` already combines convolution, history
handling, and Q/K L2 normalization. Its 128-thread block mapping fits DS4's
production shape: `Hk=16`, `Hv=48`, `D=128`, `C=10240`, and `K=4`, or 80
channel blocks. DS4 currently writes activated Q/K to global memory and then
reads and writes them again in `gdn_prep`.

The compared reference remains `PrismML-Eng/llama.cpp` commit
`41c86f7d6d0ab27c5d0529958d7ee7aa3091309f`. Trace timings are kernel-time
evidence under CUPTI, not throughput samples.

## Goals

- Fuse convolution, SiLU, Q/K normalization, and A/B activation for eligible
  Bonsai decode fronts.
- Cover ordinary one-/two-row decode and built-in-MTP verify rows 1 through 8.
- Preserve raw convolution-window order, DS4's contiguous four-value-per-lane
  reductions, snapshot values, saved pre-convolution rows, and history rules.
- Remove the intermediate activated-Q/K global round trip and one launch per
  eligible GDN layer.
- Meet both strict fused-kernel limits and improve fresh live decode medians.
- Keep generic Qwen, non-Bonsai models, other backends, and unsupported shapes
  on their existing entries and kernels.

## Non-goals and anti-goals

- Do not change `gdn_scan`, gated output RMSNorm, recurrent commit replay, or
  alpha/beta projection arithmetic in this stage.
- Do not fuse history commit into scan or redesign the scan's parallel layout.
- Do not add CUDA Graph capture to the verify path; ordinary graph capture must
  continue to work with the new kernel.
- Do not adopt PrismML's strided reduction order or relax byte equality to
  accommodate a different numerical order.
- Do not add an autotuning setting, production test switch, persistent scratch
  allocation, or new model configuration.
- Do not claim issue 59 is complete unless both full decode targets pass.

## Approaches

### Selected: shared-window convolution plus prep

Load each channel's history and all raw rows into shared memory before any
in-place write. Compute activated values into shared memory, normalize Q/K from
those values with DS4's existing reduction order, and write the final Q/K/V
rows once. A verify launch also writes the saved raw rows but leaves history
untouched. This mirrors the useful structure of PrismML's fused front while
retaining DS4's arithmetic and public state contracts.

### Rejected: commit-history plus scan fusion

This smaller MTP-only change would remove 48 history launches and about
`0.883 ms` across the traced corpus, but cannot improve MTP-off or the main
verify front. It remains a possible later stage.

### Rejected: scan plus output-norm redesign

The recurrent scan is a larger kernel-time target, but output RMSNorm requires
cross-block coordination and a new parallel layout. That is a separate,
higher-risk design and is not needed to test the measured front-end deficit.

## Implementation design

### 1. Add a production-shaped `gdn_conv_prep` kernel

Place the shared CUDA implementation in `ds4_qwen4_cuda.cuh`, where `conv`,
`gdn_prep`, tensor validation, weights, and reduction helpers already live.
Use 128 threads and one block per 128 channels. For the production shape this
launches 80 blocks rather than the 64-warp layout that would underfill the GPU.

Dynamic shared memory holds:

- `(K - 1 + T) * 128` raw history/input values;
- `T * 128` activated values; and
- `T` Q/K scale values.

Each thread owns one channel. Load all history and raw rows before writing
`qkv`, saved rows, snapshots, or history. Preserve the existing tap order and
SiLU expression. Q/K blocks are exactly one 128-value head. Four warps process
rows in parallel; each lane sums its same four contiguous activated values as
the old `gdn_prep`, followed by the same `sum()` shuffle order and scale
formulas. V blocks skip this reduction. Activate A/B in the first Q block with
the old per-row formulas and thread mapping.

For ordinary calls, write final history and any requested snapshots from the
shared raw window. For verify calls, write every raw row to `saved_rows` and
do not write history. No block may overwrite a raw value that another thread
or row still needs.

Eligibility is `1 <= T <= 8`, `D == 128`, `2 <= K <= 4`, nonzero heads, and a
channel count divisible by 128. Validate every tensor and weight before launch.
The new entry has no retry after a failed launch.

### 2. Add Bonsai public entries with exact old-path fallback

Add these declarations beside the existing GDN front declarations in
`ds4_gpu.h`:

```c
int ds4_gpu_bonsai25_gdn_front_tensor(
    ds4_gpu_tensor *qkv, ds4_gpu_tensor *history,
    const ds4_gpu_tensor *mixed, ds4_gpu_tensor *ga, ds4_gpu_tensor *gb,
    const void *map, uint64_t size,
    uint64_t conv_offset, uint64_t alpha_offset, uint64_t beta_offset,
    uint64_t ssm_a_offset, uint64_t dt_bias_offset,
    uint32_t weight_type, uint32_t n_tokens,
    uint32_t n_k_head, uint32_t n_v_head, uint32_t head_dim,
    uint32_t conv_kernel, uint32_t in_dim,
    ds4_gpu_tensor *snap, uint32_t snap_row,
    ds4_gpu_tensor *snap2, uint32_t snap2_row);

int ds4_gpu_bonsai25_gdn_front_verify_tensor(
    ds4_gpu_tensor *qkv, ds4_gpu_tensor *history,
    const ds4_gpu_tensor *mixed, ds4_gpu_tensor *ga, ds4_gpu_tensor *gb,
    ds4_gpu_tensor *saved_rows, const void *map, uint64_t size,
    uint64_t conv_offset, uint64_t alpha_offset, uint64_t beta_offset,
    uint64_t ssm_a_offset, uint64_t dt_bias_offset,
    uint32_t weight_type, uint32_t n_tokens,
    uint32_t n_k_head, uint32_t n_v_head, uint32_t head_dim,
    uint32_t conv_kernel, uint32_t in_dim);
```

The ordinary entry keeps the existing paired-F32 or stock alpha/beta projection
selection, then launches the fused front. The verify entry does the same and
adds the saved-row contract. For an ineligible shape, either entry delegates
to its exact old public counterpart before launching new work. Existing public
entries retain their implementation and behavior.

### 3. Wire only Bonsai CUDA production calls

In `qwen4_graph_linear_encode`, select the new ordinary entry only when
`ds4_model_is_bonsai25()` and the existing `qwen4_graph_fused(g, T)` path is
selected. In `qwen35_graph_linear_verify`, select the new verify entry only for
Bonsai. Keep every other call site unchanged.

Guard new CUDA-only calls with `!defined(__APPLE__) &&
!defined(DS4_ROCM_BUILD)`. Retain the exact old calls for Metal and ROCm so
Darwin introduces no unresolved symbol. The ordinary GDN graph dispatcher will
capture the new kernel through its existing encode path; verify remains eager.

## Numerical and dispatch verification

Add a production-shape public-entry oracle to `test_bonsai25_cuda.c`. Compare
all Q/K/V bytes, A/B bytes, final history, both snapshot buffers, saved raw
rows, and guard regions against the exact old entry for rows 1, 2, 3, 4, and
8. Include mixed-magnitude values that expose reduction-order changes, both
snapshot positions, zero-valued rows, and ineligible-shape fallback.
Verify that verify leaves history byte-identical and that a deliberate
reduction or early-store mutation fails the oracle.

Run focused tests with compute-sanitizer. Run the existing Bonsai graph,
recurrent, attention, host, and model-backed MTP suites, plus generic Qwen
regressions. CUPTI must show one `gdn_conv_prep` instead of `conv` plus
`gdn_prep` on eligible ordinary calls, and one fused kernel instead of
`conv_verify` plus `gdn_prep` on verify calls. Generic and fallback calls must
retain their old kernel names. Ordinary graph replay counts remain valid and
verify captures no GDN graph.

## Performance and live acceptance

Use an ignored evidence harness that calls the real old and new public entries
with production weights and shapes. Measure fresh interleaved warm samples
under CUPTI. Account for alpha/beta projection separately and compare the old
`conv + gdn_prep` or `conv_verify + gdn_prep` pair against the new
`gdn_conv_prep` kernel. Complete public-front timing must also improve.

Retain the stage only when:

1. ordinary one-row fused-kernel mean is at most **2.866 µs** and below
   **6.778436 µs**;
2. four-row verify fused-kernel mean is at most **3.423 µs** and below
   **7.144104 µs**;
3. exact old/new byte oracles, production dispatch, sanitizers, and regression
   suites pass;
4. fresh five-run live decode medians improve over **83.641 tok/s** off and
   **159.681 tok/s** with three drafts, while tokens, log-probability bounds,
   and MTP counters hold; and
5. patch export and pristine reconstruction pass.

If either strict standalone gate fails, stop, preserve the measurements,
revert the native experiment, and do not export or broaden the stage. Do not
use full-corpus timing to waive a standalone failure.

Issue 59 remains open unless fresh full-corpus medians reach at least **100.39
tok/s** off and **176.71 tok/s** with three drafts. Report the remaining gap
and timing variance even when the stage passes.

## Builder decisions

- The builder review's row-count question is settled as follows: ordinary `T=1`
  owns the strict `2.866 µs` gate because the PrismML and old-pair reference
  means are both one-row. Ordinary `T=2` requires byte equality and production
  dispatch coverage; measure and report its timing, but do not apply the
  one-row PrismML limit or stop the stage solely on its result.
- Use 128-thread channel blocks and dynamic shared memory, not one warp per
  head for the whole channel set.
- Preserve DS4's reduction order instead of copying PrismML's strided order.
- Add Bonsai entries with old-path fallback rather than changing generic Qwen
  front behavior.
- Keep alpha/beta projection outside the measured fused kernel and outside this
  stage's arithmetic changes.
- Export one native change as patch `0050` with complete provenance, then make
  one outer Conventional Commit. Do not push or open a PR.

## Measured outcome: rejected

The byte-exact implementation and production wiring passed their correctness
checks. The oracle covered ordinary rows 1, 2, 3, 4, and 8 plus ineligible
fallback, all Q/K/V, A/B, history, snapshots, saved rows, and guards. Both
planned mutations failed the oracle, focused memcheck reported zero errors,
and Bonsai graph and model-backed MTP suites passed. Apple preprocessing
retained only the two declarations after the CUDA-only call guards were
fixed. The generic Qwen4 CUDA suite retained its known unrelated Q4_K
mismatch.

The strict standalone gate then rejected the design. Each shape used a fresh
process, five excluded warm-up pairs, and 100 interleaved old/new pairs with
device-resident weights. No additional helper kernel appeared.

| Shape | Old pair mean | Fused mean | Pair saving | Required limit | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| Ordinary T=1 | 5.167650 µs | **3.746940 µs** | 1.420710 µs | 2.866 µs | **FAIL** |
| Ordinary T=2, supplementary | 5.538560 µs | 5.019230 µs | 0.519330 µs | none | reported only |
| Verify T=4 | 6.000090 µs | **7.354280 µs** | -1.354190 µs | 3.423 µs | **FAIL** |

Ordinary T=1 improved the complete public front from `8.788035` to
`7.367325 µs`, but did not meet the PrismML limit. Verify T=4 regressed the
complete front from `11.525415` to `12.879605 µs` and was slower than its old
pair. The stop rule therefore applies despite the ordinary improvement.

Native was reset to `d11f7669010b7ffefe421455d38547329795fc7e`. Live
throughput, patch export, and the full issue-level acceptance run were not
performed. No patch `0050` was exported. Issue 59 remains open.
