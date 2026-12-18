# Bonsai 2.5 Q4_0 MMVQ decode design

## Intent

Reduce the remaining three-draft decode gap to PrismML by routing supported
Bonsai Q4_0 products through DS4's existing matrix-vector quantized (MMVQ)
implementation. The implementation will quantize activations to Q8_1, as the
PrismML reference does. The author selected this numerical approach over a new
custom Q4_0/FP32 kernel.

This is the first follow-up stage after the five completed decode optimization
stages. It does not include the later Fast Walsh-Hadamard Transform (FWHT)
stage. That stage remains a separate, gated design and implementation.

## Measured basis

The final Task 5 medians on the verified PTQ1_0 model are:

| Mode | DS4 | PrismML target | Gap |
|---|---:|---:|---:|
| MTP off | 73.390 tok/s | 100.39 tok/s | 26.9% |
| Three drafts | 120.797 tok/s | 176.71 tok/s | 31.6% |

Grouped CUPTI activity for the `ordinary` decode prompt shows:

| Kernel group | DS4 MTP off | Prism MTP off | DS4 three drafts | Prism three drafts |
|---|---:|---:|---:|---:|
| PTQ1_0 products | 180.341 ms | 194.121 ms | 86.132 ms | 96.772 ms |
| Q4_0 products | 0.000 ms | 0.000 ms | 33.559 ms | 6.760 ms |
| FWHT and Q8 production | 37.924 ms | 15.919 ms | 13.553 ms | 6.116 ms |
| RMSNorm | 31.346 ms | 15.091 ms | 11.426 ms | 7.903 ms |
| Attention and position | 12.883 ms | 6.030 ms | 13.988 ms | 2.935 ms |
| Total measured kernel time | 289.801 ms | 254.407 ms | 179.472 ms | 136.871 ms |

The main PTQ1_0 products are already faster than PrismML in aggregate. They are
not part of this stage. Q4_0 is the largest single relative kernel gap with
three drafts. Closing the full measured Q4_0 difference could save 26.799 ms in
that trace, but this is not a throughput promise. CUPTI overhead and different
work between runs prevent a direct tokens-per-second prediction.

The compared PrismML source is `PrismML-Eng/llama.cpp` commit
`41c86f7d6d0ab27c5d0529958d7ee7aa3091309f`, as pinned in
`tests/e2e/bonsai25/reference.json`.

## Goals

- Use the existing Q4_0/Q8_1 MMVQ product for supported narrow Bonsai CUDA
  products.
- Restrict the numerical change to Bonsai Q4_0 products with 1 through 8
  activation rows and shapes supported by the existing MMVQ implementation.
- Preserve the current path for unsupported shapes, other weight types, other
  model families, prefill, and other backends.
- Prove the production dispatch with real-model kernel traces, not a test-only
  dispatch switch or production test hook.
- Preserve all reference token IDs, log-probability tolerances, MTP counters,
  and stream-completion behavior.
- Benchmark both MTP modes against the Task 5 baseline and report the remaining
  PrismML gap.

## Non-goals and anti-goals

- Do not change the main PTQ1_0 product, its trit extraction, or its activation
  layout.
- Do not implement the FWHT, RMSNorm, attention, or CUDA Graph changes in this
  stage.
- Do not route Qwen3.5, Qwen3.8, DFlash, or other non-Bonsai Q4_0 products
  through the new dispatch merely because they share the generic Qwen helpers.
- Do not quantize every Bonsai activation. Only activations consumed by the
  selected Q4_0 products change representation.
- Do not add a new environment variable whose only purpose is to select the
  implementation in tests or benchmarks.
- Do not weaken reference tolerances, accept token mismatches, reduce the
  corpus, or infer throughput from correctness runs.
- Do not add dependencies or require a repacked model artifact.
- Do not start the final whole-branch reconstruction and review while further
  authorized optimization stages remain under evaluation.

## Approaches

### Selected: existing reference-style MMVQ

Add a small public MMVQ wrapper for Q4_0 dense vectors and call it from a
Bonsai-only production entry. The wrapper reuses the existing Q8_1 activation
producer, Q4_0 vector dot product, stream-ordered scratch allocation, output
clear, and finite-output sanitizer.

This approach addresses the largest measured MTP gap with existing kernel
machinery. It also adopts the same Q4_0-weight and Q8_1-activation scheme as
PrismML. The numerical change is intentional and must pass the existing live
reference gates.

### Rejected: new Q4_0/FP32 kernel

A new vectorized FP32 kernel would retain the current activation format, but it
would require new kernel design, reduction proofs, and tuning. It would not
necessarily reproduce current bitwise results or match PrismML's numerical
scheme. Its performance is less certain than the existing MMVQ path.

### Rejected: combined remaining-kernel port

Changing Q4_0, FWHT, RMSNorm, and attention together would mix independent
numerical changes and make a regression difficult to isolate. These paths need
separate evidence and reviews.

## Module and API design

### MMQ/MMVQ module

Add `ds4_mmq_q4_0_dense_vec` beside the existing Q8_0 and PTQ1_0 dense-vector
entries in `cuda/mmq/ds4_mmq.cu`. Declare it in the matching MMQ public header.
It calls the existing:

```c
ds4_mmq_dense_vec_impl<GGML_TYPE_Q4_0>(...)
```

The existing implementation owns:

- Q8_1 activation quantization and padded activation layout;
- stream-ordered scratch allocation;
- `mul_mat_vec_q_switch_type` dispatch for `GGML_TYPE_Q4_0`;
- output initialization and finite-output sanitization;
- CUDA error reporting.

Do not copy or modify the Q4_0 vector dot product for this stage. Do not add a
second scratch allocator or bypass the module's stream handling.

### Bonsai production entry

Add a narrow Bonsai Q4_0 product entry that validates the model-map range,
input and output tensor sizes, dimensions, and row-stride arithmetic before
calling `ds4_mmq_q4_0_dense_vec` on `cuda_decode_stream()`.

Call that entry from `qwen4_graph_gemv` only when all of these conditions hold:

- `g->bonsai_signs` identifies a Bonsai graph;
- the weight type is `DS4_TENSOR_Q4_0`;
- the product has no Bonsai transform;
- `n_tok` is from 1 through 8;
- the input width is nonzero and supported by the MMVQ Q4_0 path, including its
  256-value alignment requirement;
- dimensions and strides pass the existing checked range validation.

The Bonsai condition is required even though the generic Qwen helper can see
Q4_0 weights for other model families. The new numerical path is a Bonsai
performance change, not a global Qwen dispatch change.

The entry returns success only after the MMVQ work is queued without a launch
error. Existing stream synchronization at the owning graph boundary remains
responsible for completion.

## Fallback and failure behavior

Unsupported Q4_0 widths, more than eight rows, other types, and non-Bonsai
graphs retain the existing `qwen4_gemv_rows` implementation. Add native coverage
for an unaligned narrow Q4_0 shape so this fallback is exercised.

Once the supported Bonsai MMVQ entry starts, any quantization, allocation, or
product-launch failure returns failure to the caller. Do not silently retry the
old product after a partial MMVQ attempt. No fallback may overwrite a partial
output or enqueue a second product on the same output.

The change must not alter decode-graph eligibility, graph keys, verify-mode
selection, MTP acceptance, or the existing no-write-back path.

## Numerical contract

The old narrow Bonsai Q4_0 path multiplies dequantized Q4_0 weights by FP32
activations. The new path first quantizes each activation group to Q8_1 and then
uses integer dot products in the MMVQ kernel. This changes rounding and can
change near-tie results.

This change is allowed only while the existing reference contract passes:

- exact pinned reference token IDs for every corpus prompt;
- existing per-token log-probability tolerances;
- no new truncation;
- stable offered, accepted, verify-row, and serial-fallback counters;
- no unexpected change to MTP-off behavior.

Native tests must compare against an independent host calculation of the
Q4_0/Q8_1 product. A double-precision FP32-activation product alone is not the
oracle for the new path. The host oracle must independently apply the production
Q8_1 group quantization contract and the Q4_0 weight decoding without calling
production codec helpers.

The builder can choose small, deterministic test values and a tolerance derived
from the existing native MMQ/Qwen suites. The tolerance must cover reduction
rounding only. It must not hide a different activation code, weight nibble,
scale, output row, or stale output element.

## Native tests

Extend the Linux CUDA Qwen3.5 quant suite or another existing portable native
Qwen/Bonsai CUDA suite through the real public Bonsai product entry. Do not add a
production test hook. Cover:

- `T = 1, 2, 3, 4, 5, 8` on supported Q4_0 widths;
- representative Bonsai widths, including 5120 and a second supported width
  with a different block count;
- odd output-row counts and padded activation rows;
- zero activation groups, signed values, and values that exercise Q8_1 ties;
- independent output contents with guard bytes and repeated calls that detect
  stale results;
- an unsupported narrow width that retains the old fallback;
- zero rows, excessive rows, invalid widths, short model maps, and short input
  or output views;
- a mutation check proving that changing an activation changes the selected
  product result.

Run the focused suite under compute-sanitizer memcheck. Run the existing Bonsai
CUDA, host, and MTP suites, the Qwen3.5 host, oracle, quant, recurrent,
attention, and verify-graph suites that are available on this checkout, and
`devenv shell -- ds4-check --model qwen35`. Run the complete static gate after
the native patch is exported.

## Live correctness and dispatch proof

Use only `/tmp/bonsai25-decode-parity-PTQ1_0.gguf` after confirming its pinned
SHA-256 and size. Do not use the changing `/mnt/external` artifact.

Run the existing Bonsai live harness on the RTX 3090 with graphs enabled. First
run MTP-off and three-draft `ordinary` smoke checks. Then run one warmup and
five measured iterations in each mode over all five prompts. Every measured run
must have five-of-five passing prompts, zero token mismatches, no truncation,
and stable MTP counters.

Record one three-draft CUPTI activity trace of `ordinary`. It must show Q4_0
`mul_mat_vec_q` kernels on the new path and show that the old generic
`qwen4_cuda::matvec<2>` and `matvec_rows<2>` launches no longer serve supported
Bonsai Q4_0 products. Count and name the remaining old launches if any. Do not
claim dispatch coverage from the native unit test alone.

Keep the CUPTI kernel summary, trace command, JSONL results, and exact live
commands with the stage evidence. Distinguish a complete CSV from a clean tracer
exit if the known tracer-shutdown problem occurs.

## Benchmark and stop gates

Compare the new medians and ranges with the Task 5 measurements:

| Mode | Task 5 baseline | PrismML target |
|---|---:|---:|
| MTP off | 73.390 tok/s | 100.39 tok/s |
| Three drafts | 120.797 tok/s | 176.71 tok/s |

Use the same graph configuration, prompts, warmups, measured counts, model, and
GPU as Task 5. Report all runs, not only the fastest. Investigate a material
aggregate regression before retaining the stage. Do not use a single CUPTI trace
as the throughput measurement.

After correctness, memcheck, static, and independent review pass, report:

- the measured Q4_0 kernel-time change;
- both new decode medians and their ranges;
- whether either PrismML target is met;
- the next leading relative kernel gap.

If a target remains open and FWHT/Q8 remains a leading relative gap, prepare the
separate FWHT design under the author's selected approach. Do not implement it
as part of this Q4_0 stage. If the Q4_0 change fails parity or regresses the
aggregate without a clear explanation, stop for an author decision instead of
starting FWHT.

## Patch, commit, and review workflow

- Write a failing native dispatch/numerical test before production changes and
  retain its RED output.
- Commit native changes in `.ds4/tree` with the required upstream, retirement,
  and carried-commit trailers.
- Export the native commit through `devenv shell -- ds4-export --force` and
  commit the generated patch and evidence downstream. Never stage `.ds4/`.
- Preserve the existing native stash and keep both worktrees clean after each
  implementation and review round.
- Use the author-selected worker and reviewer models. A fresh reviewer examines
  the implementation and evidence before the stage is accepted.
- Keep each fix as a new commit. Do not amend, rebase, force-push, or merge
  during implementation and review.

## Builder decisions

The builder can settle these details without another author decision:

- exact native fixture dimensions within the stated representative shapes;
- deterministic input patterns and the native numerical tolerance justified by
  the independent Q4_0/Q8_1 oracle;
- placement of the Bonsai wrapper within the existing Bonsai/Qwen CUDA modules,
  provided MMQ owns quantization and the product;
- test-file selection among existing native Qwen/Bonsai CUDA suites;
- exact evidence filenames and benchmark scripting that reuses the Task 5
  procedure;
- native and downstream commit subjects consistent with the repository history.

The builder must not broaden dispatch, change the selected numerical scheme,
add a test-only production switch, or reduce any correctness gate.
