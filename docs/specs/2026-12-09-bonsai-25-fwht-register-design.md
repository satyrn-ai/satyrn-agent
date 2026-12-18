# Bonsai 2.5 register/warp FWHT-Q8 design

## Intent

Reduce the remaining PrismML decode gap by changing only DS4's fused Bonsai
FWHT/Q8 activation producer. The author selected the PrismML-style 512-thread
register/warp approach after fresh like-for-like CUPTI profiling.

## Measured basis

The issue 59 baseline is outer commit `1b0f35ad45d2a329f6bc17200d2feb86e943a5fa`
on the pinned RTX 3090 / sm_86 model. Fresh `ordinary` decode traces preserve
exact generated tokens and MTP counters. The profiling summary is in the local
`.superpowers/sdd/2026-12-09-bonsai-25-prismml-parity/profile-summary.md`.

| Group | MTP-off DS4 minus PrismML | Three-draft DS4 minus PrismML |
| --- | ---: | ---: |
| FWHT/Q8 production | +22.114 ms | +7.905 ms |
| Attention/position | +6.903 ms | +11.333 ms |
| RMSNorm | +17.296 ms | +3.481 ms |
| GDN/convolution | +10.309 ms | +7.656 ms |
| PTQ1_0 products | -8.088 ms | -6.558 ms |

DS4's main fused kernel averages 4.114 us with MTP off and 4.183 us with three
drafts. PrismML averages 2.573 us and 2.489 us. DS4 uses 1,024 threads and a
shared-memory butterfly; PrismML uses 512 threads, two values per thread,
register/warp stages, and register-resident quantization.

These are single-trace CUPTI measurements, not throughput promises. The
PrismML server window includes a cached four-token prefill, so host-side gap
differences are not evidence for an implementation stage.

## Goals

- Keep the existing `ds4_mmq_ptq1_0_fwht_q8` public entry and support rules.
- Use 512 threads and two register-held values per thread for a 1024-value
  transform block.
- Preserve DS4's permutation, sign application, ascending butterfly arithmetic,
  post-transform normalization, and planar Q8_1 encoding byte for byte.
- Preserve the standalone forward/inverse transform and all fallback paths.
- Preserve exact generated tokens, MTP counters, graph eligibility, and zero
  unexpected serial fallbacks on all five pinned prompts in both modes.
- Reduce the fused kernel's mean launch time toward the pinned PrismML kernel
  and publish fresh decode benchmarks against the issue 59 targets.

## Non-goals and anti-goals

- Do not change PTQ1_0 products, Q4_0 products, RMSNorm, GDN, attention, or
  CUDA-Graph coverage in this stage.
- Do not adopt PrismML's pre-transform scale placement; DS4 currently
  normalizes after the butterfly and that rounding order stays unchanged.
- Do not add a production test switch, a new model setting, or a second public
  FWHT entry used only by tests.
- Do not weaken numerical tolerances, generated-token parity, corpus coverage,
  or unsupported-shape refusal.
- Do not claim full issue 59 parity unless both uninstrumented decode medians
  meet their targets with one warmup plus five measured runs.

## Approaches

### Selected: 512-thread register/warp fused producer

Keep one CUDA block per `(row, 1024-value transform block)`. Each thread loads
two values at `tid` and `512 + tid`, including the existing source permutation
and signs. Run strides 1-16 with warp shuffles, strides 32-256 through shared
memory, and stride 512 between the two registers. Quantize both register values
using the existing post-transform norm and planar layout.

This follows the measured reference design while preserving DS4's arithmetic
order. The public API and caller do not change.

### Rejected: shared-memory-only thread tune

Using 512 threads with the existing shared-memory butterfly is a smaller edit,
but retains every shared-memory stage and barrier. It does not address the
main structural difference measured against PrismML.

### Rejected: attention-first stage

Attention/position has the largest three-draft deficit, but a smaller MTP-off
deficit and a broader implementation surface. It remains a separate candidate
after the FWHT stage is measured.

## Module and test design

`cuda/mmq/bonsai25_fwht.cuh` retains the existing shared-memory helper for the
standalone forward/inverse transform. Add a private fused-forward helper for
the fixed 1024/512 geometry; do not generalize the standalone API.

`cuda/mmq/ds4_bonsai25_fwht.cu` keeps its existing validation and C entry. Only
the fused kernel's register layout, butterfly, quantization reads, and launch
geometry change. Its file remains a single focused module.

Extend `tests/test_bonsai25_cuda.c` at the existing fused public test boundary.
The tests compare against the standalone transform plus independent planar
encoder, cover multiple rows and transform blocks, assert scales and integer
sums, and include sign/permutation and mutation checks. Existing support,
non-finite, refusal, graph, fallback, Q2_0, PQ2_0, FP32, and Qwen suites remain
unchanged and must pass.

## Verification

The red performance gate is the local `fwht_mean_gate.py`: it currently fails
at DS4/PrismML mean ratios 1.599 (off) and 1.680 (on). After implementation,
repeat fresh traces and the gate, then run all correctness and compatibility
suites. Run one warmup plus five measured full-model executions per mode and
record medians, ranges, exact commands, traces, host-gap limitations, and the
remaining issue 59 gaps in `docs/reports/bonsai-2-5-27b-validation.md`.
