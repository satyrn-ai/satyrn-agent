# Bonsai 2.5 Decode Parity Design

Status: proposed for author approval.

## Intent

The first Bonsai CUDA performance project made prefill faster than PrismML and
brought decode to 55.9% of PrismML with three drafts. Profiling shows that the
PTQ1_0 product is no longer the main decode bottleneck. This project targets
the remaining measured gaps without weakening token parity or changing the
patch-series workflow.

Issue: <https://github.com/satyrn-ai/satyrn-agent/issues/56>
Base: `eb74a6717f26678ec0cc00ef85271171a4ad2cdb`
Worktree: `.worktrees/bonsai-25-cuda-performance`
Branch: `feat/bonsai-25-decode-parity`

## Measurements and targets

All DS4 figures below are wall times for 24 generated tokens on the profiled
prompt. PrismML figures come from the same RTX 3090 comparison. The current
full-corpus DS4 medians and the older single-pass PrismML rates are:

| Mode | DS4 prefill | PrismML prefill | DS4 decode | PrismML decode |
|---|---:|---:|---:|---:|
| MTP off | 865.70 tok/s | 644.29 tok/s | 61.08 tok/s | 100.39 tok/s |
| Three drafts | 633.06 tok/s | 489.08 tok/s | 98.70 tok/s | 176.71 tok/s |

The decode targets are **100.39 tok/s with MTP off** and **176.71 tok/s with
three built-in drafts**. Prefill must not regress below the previous project's
50% acceptance threshold, but further prefill optimization is not a goal.

Largest measured gaps on `ordinary` (DS4 versus PrismML):

| Kernel group | MTP off | Three drafts | Meaning |
|---|---:|---:|---|
| GDN alpha/beta projections | 66.2 / 0.0 ms | 70.7 / 8.8 ms | DS4 launches two small F32 products per GDN layer; PrismML fuses them |
| Bonsai transform + Q8 quantization + output sanitize | 44.4 + 21.7 + 21.9 ms | 10.9 + 5.9 + 5.7 ms | DS4 materializes transformed floats and scans products again; PrismML fuses transform and quantization |
| Main planar PTQ1_0 product | 130.2 / 112.6 ms | 116.0 / 132.9 ms | DS4 is already competitive; further trit-only tuning is not the first step |
| Host/idle time | 65.4 ms | 35.7 / 23.5 ms | CUDA Graph capture may help after the larger kernel gaps are addressed |

## Goals

- Match or exceed the two decode targets on the same GPU, model, prompts, and
  generation settings, while retaining the existing live parity contract.
- Fuse and accelerate the F32 GDN alpha/beta projections for one through eight
  rows, including built-in MTP verification.
- Fuse forward Bonsai FWHT, sign/permutation handling, and Q8_1 activation
  quantization for the narrow planar PTQ1_0 path.
- Preserve finite-output sanitization without a separate full-output kernel on
  the optimized planar path.
- Correct cumulative MTP benchmark counters before using them for acceptance.
- Reuse DS4's existing decode-island CUDA Graph infrastructure for static GDN
  subgraphs only if post-fusion measurements show that launch overhead still
  matters.
- Keep each optimization only when its focused correctness tests, live token
  parity, and before/after benchmark justify it.

## Non-goals

- Further PTQ1_0 trit extraction, MMVQ, or MMQ tuning without new profile
  evidence that the product is again a leading bottleneck.
- Metal, ROCm, Vulkan, SYCL, CPU, multi-GPU, or other model-family optimization.
- Q2_0, PQ2_0, inverse embedding transforms, or wide-prefill fusion changes.
- Capturing position-dependent sparse attention or the host-controlled MTP
  draft/select/commit loop in CUDA Graphs.
- A wholesale PrismML runtime port, replacement attention/RMSNorm stack, or
  llama.cpp server backend.
- Looser log-probability tolerances, accepted token mismatches, timing checks
  in unit tests, or single-pass performance claims.
- A promise to merge below the decode targets. If the selected work does not
  reach them, report the remaining measured gap and obtain a new author
  decision before expanding scope or accepting it.

## Selected approach: measured stages

Implement the two large kernel fusions independently, benchmark each, correct
the benchmark counters, and gate CUDA Graph work on a fresh profile. This keeps
numerical changes diagnosable and addresses the largest proven gaps first.

### Rejected: full PrismML port

Porting graph capture, fused projections, RMSNorm, attention, and MTP changes
at once could reach parity, but it would combine too many numerical and
stateful changes to diagnose safely. The measurements do not justify that risk.

### Rejected: graphs first

The existing per-island graph machinery makes a GDN capture feasible, but graph
capture cannot recover the much larger alpha/beta and transform/quantization
kernel gaps. It also cannot directly capture dynamic sparse-attention launch
shapes or the host-controlled MTP loop.

## Design

### Stage 0: make MTP benchmark counters per prompt

`tests/test_bonsai25_live.c` currently reads cumulative session counters after
each prompt and adds those cumulative values to the corpus totals. Later
prompts therefore count earlier work again.

Take a counter snapshot after prefill and before decode, take another after the
prompt, and report their difference for `drafts_offered`, `verify_calls`,
`verify_rows`, and `serial_calls`. Reject an underflow instead of wrapping;
this indicates an unexpected session reset. `max_rows` remains a session
high-water mark and is never summed as a delta. Keep the JSON field names and
summary schema unchanged.

Put the checked subtraction in the shared Bonsai test helper so the host test
can prove ordinary deltas, zero deltas, and underflow refusal without a model.
A focused host test must fail against the old cumulative aggregation before
the live harness is changed.

### Stage 1: paired F32 GDN alpha/beta projection

Add one production paired-projection kernel in the Qwen4 CUDA module and use it
from both `ds4_gpu_qwen4_gdn_front_tensor` and
`ds4_gpu_qwen35_gdn_front_verify_tensor` when:

- the weight type is F32;
- `1 <= T <= 8`;
- both weight ranges, both output tensors, and the input tensor are valid; and
- the launch geometry and alignment are supported.

The kernel assigns one 256-thread block to each value head. Its warps walk the
input row with vectorized loads where alignment permits, load each activation
once for both dot products, and accumulate alpha and beta for every row. A
deterministic shared/warp reduction writes the two separate output tensors.
The two weights remain independent model-map ranges; no repacked model artifact
or new persistent weight layout is required.

This replaces the two small `ds4_gpu_qwen4_dense_mm_tensor` launches on the
optimized path. Unsupported types, row counts, shapes, or alignments retain the
existing two-product implementation. Validate every range and tensor before
launching or publishing model-cache state. A launch failure returns failure;
it must not silently run a second product after partial work.

Tests will call the real paired path and the existing GDN front entries. Cover
`T = 1, 2, 4, 8`, the Bonsai `Hv = 48` and `K = 5120` shape, a smaller odd/tail
shape, independent alpha/beta values, exact-zero rows, output guard bytes, and
all rejected layouts. Compare against independent double-precision host dot
products followed by the existing GDN preparation reference. Extend the
existing one-row-versus-verify test with an F32 case so every row and recurrent
state remains byte-identical across row counts.

### Stage 2: fused forward FWHT/Q8 and epilogue finite guards

#### Fused activation production

Add a narrow PTQ1_0 product entry that accepts the original FP32 activations,
the sign tensor and offset, and the forward transform metadata. It is selected
from `qwen4_graph_gemv` only for Bonsai PTQ1_0 shapes supported by the planar
product and the fused transform:

- forward, not inverse;
- `1 <= T <= 8`;
- 1024-value FWHT blocks;
- widths divisible by 1024 and by the Q8_1 group size;
- supported sign offset, optional GDN value-head permutation, and launch grid;
- a valid planar PTQ1_0 weight shape.

Other shapes retain the existing materialized transform, Q8 quantization, and
product. Wide prefill, inverse embedding transforms, and Q2_0 stay on their
current paths.

The MMQ module owns the fused kernel because it owns the stream-ordered Q8_1
activation pool. It allocates the same padded `block_q8_1` buffer as the current
planar path, writes it directly, and then calls the existing planar PTQ1_0
product. No second scratch allocator or transformed-FP32 graph buffer is used
on this path.

Extract the existing sign/permutation/FWHT device steps into one shared helper
used by both the existing transform and the fused kernel. Preserve the current
floating-point stage order, normalization, sign direction, and permutation.
For each 32-value group, reproduce the current Q8_1 contract exactly: finite
FP32 transformed values, `amax`, scale, nearest signed-byte codes, exact integer
activation sum, and zero padding through the planar row stride. Use the same
CUDA stream and graph-capture-compatible pool lifetime as the existing code.

#### Finite outputs without a separate sanitizer

The separate `ds4_mmq_sanitize_f32` launch currently converts every non-finite
product output to zero. Add the same `isfinite(v) ? v : 0.0f` guard to the
planar PTQ1_0 epilogue and skip the trailing sanitizer only for that path.
Other MMQ/MMVQ types and the non-planar fallback retain their existing
sanitizer. Test finite values and positive overflow, negative overflow, and
NaN-producing products, plus output guards, so removing the pass cannot hide a
non-finite result or an unwritten element.

#### Correctness proof

Extend `test_bonsai25_cuda.c` through the real fused product entry. An
independent host reference performs sign/permutation, FWHT, Q8_1 quantization,
and the unbiased-trit product without production codec helpers. Cover:

- `T = 1, 2, 4, 8`;
- Bonsai widths 5120, 6144 (including the grouped permutation), and 17408;
- multiple FWHT blocks, zero rows, signed values, and padded Q8 rows;
- all supported transform and product dispatch boundaries;
- output and scratch guard bytes;
- null, short, overflowing, unsupported-block, bad-permutation, and excessive
  grid refusals before launch or cache mutation;
- finite-output behavior and a non-vacuity check that changing a sign changes
  the product.

Run the existing Bonsai CUDA/host/MTP and Qwen CUDA suites. Profile the live
path once to confirm that the old transform, Q8 quantization, and sanitizer
launches disappear on supported narrow products rather than merely adding an
unused fast entry point.

### Stage 3: parity and benchmark gate after each kernel stage

Use the pinned `/tmp/PTQ-copy.gguf`, `tests/e2e/bonsai25/reference.json`, RTX
3090, context 4096, greedy seed 1, and 24 generated tokens per prompt. For MTP
off and three drafts:

1. Run all five live prompts and require zero token mismatches and the existing
   log-probability tolerances.
2. Run one warmup and five fresh measured full-model executions.
3. Aggregate total prompt tokens / total prefill time and total generated
   tokens / total decode time for each pass; report median and range.
4. Save JSONL, exact commands, native and downstream commits, GPU, compiler,
   model SHA-256, failures, cache hits, and truncation counts.
5. Compare against the Stage 0 baseline and the two PrismML decode targets.

Do not retain a kernel stage that fails parity or regresses the aggregate
without a clear explanation and author approval. Stop the optimization work
when both decode targets are met and all correctness gates pass.

### Stage 4: conditional static GDN CUDA Graph capture

If either target remains unmet after Stage 2, repeat the same CUPTI activity
profile. Separate remaining kernel time from host/idle time. Implement graph
capture only if the static GDN subgraphs account for enough launch overhead to
be worth their complexity; otherwise report the new leading bottleneck and ask
for a decision rather than adding graphs blindly.

When justified, reuse `ds4_gpu_decode_graph_begin/end/abort` around the static
GDN layer encode, for ordinary one-row decode and supported verify rows. Do not
capture sparse attention, positional kernels, host readback, sampling, or MTP
control flow.

The graph key must include the layer, row count, commit versus no-write-back
verify mode, and every activation/model-map pointer baked into the encode.
Initially refuse capture when snapshot buffers or other mode-dependent
pointers make the existing key insufficient; those cases stay eager. Use the
existing warm-eager, capture-and-launch, then replay state machine. Any capture
failure aborts and re-encodes eagerly so no token's work is lost. Invalidate
captured graphs in `qwen4_graph_free` before releasing their buffers.

Add native coverage that runs the same GDN sequence eagerly, captured, and
across several replays with changed inputs. Compare output rows, decay/beta,
convolution history, recurrent state, and guard bytes byte-for-byte. Exercise
capture failure fallback and `DS4_CUDA_DECODE_GRAPHS=0`. Then rerun the full
live parity and benchmark gate and keep graph capture only if it improves the
median without a parity or stability regression.

### Stage 5: final verification and reporting

Regenerate `patches/qwen35/` with `ds4-export` after native commits and run
`ds4-check --model qwen35`. Run the focused native suites, complete static
gate, portable shell suite, model-free coverage suite, and clean CPU/CUDA
reconstruction builds required by the repository. Record results in
`docs/reports/bonsai-2-5-27b-validation.md`.

The final report must distinguish:

- functional parity from throughput;
- medians from ranges and warmups;
- DS4 medians from the older single-pass PrismML comparison;
- targets met from targets still open; and
- measured facts from estimates.

If a target remains open, include the post-optimization profile and a concrete
next recommendation. Do not claim decode parity or merge readiness from a
relative speedup alone.

## Interfaces and ownership

- Native edits and commits occur only in `.ds4/tree`; generated patch files are
  exported downstream and `.ds4/` is never staged.
- Existing public transform and unfused product entries remain available for
  fallback, inverse transforms, tests, and unsupported shapes.
- New paired and fused entries are production paths used by the Qwen graph,
  not test-only dispatch switches.
- The MMQ module continues to own Q8 activation allocation and stream/pool
  behavior. The Qwen graph owns transform selection and model metadata.
- The existing decode-graph API remains the only CUDA Graph state machine;
  Qwen code supplies capture eligibility, keys, and invalidation.
- Preserve required PrismML attribution for adapted fusion algorithms.

## Builder decisions already made

- Implement in the existing isolated worktree with one writer at a time.
- Use RED-GREEN native tests for each behavior change; no performance timing
  assertions in unit tests.
- Benchmark after Stages 1 and 2 rather than waiting to diagnose a combined
  numerical change.
- Treat Stage 4 as conditional on a fresh measurement, not mandatory scope
  when the decode targets have already been met or idle time is not the main
  remaining gap.
- Do not push, merge, or update the shared PR stack without explicit author
  approval.
