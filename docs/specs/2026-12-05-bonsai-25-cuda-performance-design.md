# Bonsai 2.5 CUDA Performance Design

Status: approved direction from #56; implementation in progress on
`feat/bonsai-25-cuda-performance`.

## Intent

PR #49 made Bonsai 2.5 PTQ1_0 inference correct, but its scalar CUDA matrix
products are 10-16 times slower than PrismML in the same RTX 3090 comparison.
This project improves prefill and decode without weakening the parity,
validation, model-refusal, or patch-series contracts established by #49.

Issue: <https://github.com/satyrn-ai/satyrn-agent/issues/56>
Correctness base: `873b10f49cb0d7950eb4e9cdc78263025b1b8ed4`.

## Goals

- Use Q8_1 activations, packed trit extraction, and `dp4a` for PTQ1_0 narrow
  products (ordinary decode and narrow MTP verification).
- Use the tiled MMQ implementation for wider products (prefill).
- Reach at least 50% of PrismML's same-GPU MTP-three-draft aggregate rates,
  or record the remaining gap and obtain explicit author acceptance before
  merge. The corresponding initial thresholds are 244.54 prefill tok/s and
  88.36 decode tok/s on the benchmark recorded in #56.
- Preserve zero token mismatches on the five pinned live prompts and keep all
  existing host, CUDA, MTP, and reconstruction checks meaningful.

## Non-goals

- Metal, ROCm, Vulkan, SYCL, or CPU optimization.
- Changes to Q2_0, PQ2_0, other model families, or unrelated MMQ types.
- A llama.cpp server/library backend or a replacement for the DS4 runtime.
- Loosening numerical tolerances or removing correctness cases to accommodate
  the optimized path.
- Treating a single fast run as proof of acceptable performance.

## Constraints

- Edit the materialized `.ds4/tree` only; commit there and regenerate
  `patches/qwen35/` with `ds4-export`. Never commit generated `.ds4/` output.
- Keep the existing public Bonsai tensor entry point and its validation
  behavior. Optimized dispatch must fail before launch for unsupported shapes
  and must not mutate model-range caches before validation succeeds.
- Reuse the vendored MMQ/MMVQ Q8 activation allocation, stream ordering, and
  CUDA Graph behavior. Do not add a second global scratch allocator.
- Keep the legacy scalar kernels as the fallback until the optimized paths
  pass their independent oracles and live checks.
- Run one warmup and at least five measured full-model passes per final
  configuration. Report median and range, exact commands, hardware, compiler,
  model hash, and remaining limitations.
- Preserve required attribution for algorithms or code adapted from PrismML.

## Approaches

### Extend the vendored MMQ/MMVQ framework (selected)

Add GGML type 143 and its PTQ1_0 codec to `cuda/mmq/`, expose dense wrappers,
and route the existing Bonsai entry point through MMVQ for narrow products and
MMQ for wide products. This reuses the existing activation quantizer, pooled
scratch, CUDA stream handling, and tensor-core/DP4A machinery. It has the
largest initial codec diff but the least new runtime infrastructure and the
best path to the performance target.

### Build separate Bonsai-only Q8 kernels (rejected)

A small dedicated implementation would be easier to read initially, but it
would duplicate Q8 quantization, scratch lifetime, multi-device behavior, and
CUDA Graph fixes already present in `cuda/mmq/`. A separate eight-token or
small-tile kernel would also need another redesign to match MMQ prefill
throughput.

### Delegate Bonsai to llama.cpp (rejected)

This would replace the runtime architecture and violate the Bonsai design's
explicit anti-goal. It would not preserve DS4 session, MTP, and patch-series
contracts as a focused performance change.

## Design

### Shared codec and metadata

Define `GGML_TYPE_PTQ1_0 = 143`, its 128-value/28-byte block metadata, and the
packed block structure in the vendored stubs. Keep the existing DS4 tensor
code unchanged. Add the packed trit extraction helper once and use it from
both MMVQ and MMQ so their weight interpretation cannot diverge.

The activation quantizer remains the existing Q8_1 implementation: 32 values
per block, `d = amax / 127`, nearest signed-byte codes, and an exact integer
activation sum. The dot product uses unbiased digits `{0,1,2}` and computes
`sum((q - 1) * a) = sum(q * a) - sum(a)` exactly before applying the weight
and activation scales.

### Narrow MMVQ path

Add a dense `ds4_mmq_ptq1_0_dense_vec` wrapper for `1 <= N <= 8`. It uses the
existing Q8_1 pool and `mul_mat_vec_q_switch_type`, plus a PTQ1_0 vector dot
that extracts four trits at a time with packed multiplication and byte
permutation and accumulates with `dp4a`. The Bonsai entry point selects this
path first and retains the scalar implementation as a guarded fallback.

### Wide MMQ path

Add PTQ1_0 MMQ traits, tile loading, vector arithmetic, explicit instantiation,
and a dense `ds4_mmq_ptq1_0_dense` wrapper for `N > 8`. Use the same Q8_1 MMQ
activation and stream-aware pool as existing dense types. The initial dispatch
uses MMQ for every wide shape accepted by the existing entry point; unsupported
kernel shapes fall back without hiding a launch error.

### Correctness proof

Extend the existing native Bonsai CUDA test through the real public entry
point. An independent host reference quantizes the activation rows and computes
the PTQ product without calling production codec helpers. Cover zero, positive,
and negative trits, exact-zero activations, `N = 1, 2, 4, 8`, wide boundaries,
and the real Bonsai widths. Existing scalar tests remain available for the
fallback; optimized-path expectations come from the independent Q8 reference,
not from output captured from the implementation.

Run the existing Bonsai host/CUDA/MTP tests, Qwen regressions, and the live
five-prompt parity harness after each dispatch change. Use the benchmark only
after correctness is green.

### Measurement and completion

First measure MMVQ alone, then MMQ. Record kernel or stage profiles if
available, but do not require installing a profiler to make progress. After
both paths land, repeat the full-model comparison and update the validation
report. If the proposed threshold is not met, use the measurements to decide
whether to improve activation layout, launch geometry, or FWHT overhead next;
do not claim completion based only on a relative speedup.

## Builder Decisions

- Use inline execution in the existing worktree, with one fresh-context review
  at the end if delegation is authorized; otherwise perform and disclose a
  separate self-review.
- Keep the existing test binary and public tensor API rather than add a
  test-only optimized entry point.
- Add no timing threshold to the unit test suite. Performance acceptance uses
  the full-model benchmark so shared runners do not become flaky.
