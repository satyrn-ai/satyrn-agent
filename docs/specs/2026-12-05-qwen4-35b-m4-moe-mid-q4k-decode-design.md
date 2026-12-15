# Qwen4-35B M4 Q4_K MoE Mid Decode Design

Date: 2026-12-05
Branch: `feat/qwen4-35b-ds4`

## Intent

Beat llama.cpp decode throughput on M4 Max by optimizing the remaining Q4_K
MoE gate/up mid kernel without changing the stock GGUF or arithmetic. Keep exact
64-token parity and external-MTP limitations explicit and unchanged.

## Evidence

Current default decode is about 69.76/69.10 t/s; the robust llama.cpp target is
above 71 t/s. The latest validated profile assigns **2.242 ms/token** to
`kernel_qwen4_moe_mid_q4k`, about **14.9%** of attributed decode work. Its 467
MB/token weight stream runs at about 208 GB/s, while the specialized Q6_K down
kernel is substantially more efficient on the same model class.

The current per-token Q4_K mid loop issues scalar loads for scales and packed
nibbles. The existing grouped `qwen4_moe_mid_q4k_pass` already demonstrates the
same decode with word loads and `float4` activations and is tested bit-for-bit
against the per-token kernel. DeepSeek identified this as the highest-confidence
remaining target. A 30–40% mid-stage reduction projects to about 4.5–6%
end-to-end improvement, enough to challenge llama.cpp.

## Goals

- Add an opt-in exact Q4_K mid kernel using word loads, a full-row-tile fast
  path, and bounded two-block lookahead.
- Preserve group/lane mapping, scale/min decoding, gate/up accumulators,
  per-element expression order, simd reductions, and silu multiplication.
- Cover stock in_dim=2048, ff_dim=512, Q4_K routed weights, and T≤3. Preserve
  invalid-expert zeroing, ragged output guards, shared Q8_0 handling, and all
  existing grouped/M3 Ultra/M5 paths.
- Use the existing NR/NSG sweep to characterize the current kernel, then select
  the candidate's measured NSG without changing unrelated defaults.
- Require generic-bitwise and full-model byte-identical outputs before any
  default promotion.

## Non-goals

- No llama.cpp reassociated masked-integer Q4_K formulation, scale-prefix sums,
  accumulator splitting, K-split, or vector-dot substitution.
- No NR=4, Q8_0 shared-slot rewrite, generic `qwen4_row_dot` rewrite, Q4_K down,
  external MTP, CUDA/ROCm, NAX, or multi-GPU work in this first change.
- No prefill or existing grouped-kernel changes.
- No numerical tolerance relaxation or claim of exact chat parity.

## Approaches

1. **Exact per-token word-load/lookahead kernel (selected).** Uses the proven
   grouped decode as a reference while leaving its implementation untouched.
2. Direct use of the grouped kernel. Rejected because it adds list/dispatch
   overhead and expert grouping has no reuse benefit for ordinary T=1 decode.
3. llama.cpp's dense reassociated formulation. Rejected because it changes the
   numerical contract.

## Kernel and dispatch

Add `kernel_qwen4_moe_mid_q4k_pf` and append its enum/name entry. Add
`ds4_gpu_qwen4_moe_mid_q4k_pf_enabled(...)` with an Apple declaration and
non-Apple inline zero fallback.

Select it only for routed Q4_K, `in_dim == 2048`, `ff_dim == 512`, T≤3, and
`DS4_QWEN4_Q4K_MID_PF=1`; the initial no-override default is off. After the
acceptance gates, the no-override default is `ds4_gpu_device_is_m4_max()` and the
selected NSG. Explicit 0/1 remains device-independent and keeps rollback.

For each `(token, slot)` and NR=2 row tile:

- Compute row0, bounds, selected expert, expert base, and mid layout exactly as
  the generic per-token kernel. Routed and shared Q4_K slots both use the new
  word-load path; stock shared gate/up is also Q4_K. A non-Q4_K shared slot,
  such as the Q8_0 test fixture, keeps its existing `qwen4_row_dot` calls.
- For every gate/up block, use the grouped kernel's packed reads: one uint for
  d/dmin, uint3 scales, and uint2 for each lane's eight packed nibbles. Decode
  scales and minima to the same values and use `float4` loads for each activation
  half.
- Preserve `group = tiisg/4`, `l = (tiisg%4)*8`, the shift, ascending elements,
  separate gate/up accumulators, and the existing expression
  `(ds * q - dmin) * y` without an explicit FMA or re-factored scale term.
- Keep the existing per-lane accumulation chain and final simd_sum/silu/up
  multiplication. Invalid experts write zero exactly as the generic kernel.
- Use a full-tile block loop when `row0 + NR <= out_rows` and a guarded ragged
  tail otherwise.
- Where a full pair of blocks exists, issue both blocks' loads before decoding
  either, then replay block order `ib`, `ib+1`. Keep a guarded odd-block tail.
  No read may cross a row, activation range, or expert payload.

Add `DS4_QWEN4_Q4K_MID_PF_NSG=1|2|4|8` for variant measurement, defaulting to
the existing geometry's 2 until a winner is measured. Invalid values fall back
to 2. The generic NR/NSG path remains available with `DS4_QWEN4_Q4K_MID_PF=0`.

## Tests and numerical acceptance

Add `test_moe_mid_q4k_pf()` with stock in_dim=2048, ff_dim=512, stock Q4_K
shared gate/up plus a Q8_0 fallback arm, T=1/2/3, NSG variants, invalid expert
IDs, and output guards. Reset output per arm. Require an independent double
reference and generic-bitwise output at every variant, including both shared
types and zeroed invalid expert. The gated stock shape is uniform:
`in_dim=2048`, `ff_dim=512`, so the final one-row kernel has no row or block tail.

The first test fails because the predicate does not exist, then passes after the
candidate implementation. Run the existing `test_moe_grouped` and Q4_K mid
integration tests unchanged. Capture fixed autoregressive logits for generic and
candidate and require all 248320 values byte-identical, same token IDs and argmax
4105, KL 0, and maximum difference 0.

## Final implementation

The promoted kernel is `kernel_qwen4_moe_mid_q4k_word`, with one row and one
superblock per lane iteration and explicit FMA replay. The two-block prefetch
candidate was slower and was removed before promotion. A later review flattened
its remaining two-phase arrays and unreachable loops without changing outputs.
Adding the Q4_K down kernel initially changed mid code generation; explicit FMA
was therefore pinned before the combined mid+down logits gate. The `_pf` API and
environment names remain historical rollback identifiers in this series; renaming
them is deferred cleanup, not a behavior change.

## Performance acceptance and rollback

- First run the existing NR∈{1,2} × NSG∈{1,2,4,8} sweep to characterize the
  current kernel. Record encoder times and do not infer an improvement without
  a same-binary A/B.
- Screen the candidate's NSG values at 2048, then capture final 50-step
  generic/selected profiles. Use stage shares for end-to-end projections;
  absolute instrumented times are not production tok/s.
- Run seven interleaved fresh-process ABBA pairs at 2048 and 8192 with identical
  prompts and 128 generated tokens. Promote only if both medians improve by at
  least 1% and at least 6/7 pairs improve at each context. The threshold is
  fixed before benchmarking.
- Run three final default processes and fresh pinned llama.cpp processes per
  context. Do not claim superiority from slow llama.cpp outliers; use the raw
  distributions and a robust median comparison.
- If the candidate is slower or numerically different, leave it opt-in or remove
  it. `DS4_QWEN4_Q4K_MID_PF=0` always restores the previous path.

## Delivery

Use test-first scratch commits, export sequential patches with required
trailers, update the patch ledger, and reconstruct with
`ds4-check --model qwen35`. Run reconstructed native/frontend/session-state
suites, full static gate, portable shell suite, model-free Python with 100%
coverage, non-Apple fallback compile, and `ds4-eval` hard-smoke with regrade.
Run independent structural and correctness reviews, push the authorized branch,
and update draft PR #50 with fresh review evidence. Do not merge or mark ready.
