# Qwen4-35B M4 Q4_K Down Decode Design

Date: 2026-12-05
Branch: `feat/qwen4-35b-ds4`

## Intent

Turn the near-parity interleaved llama.cpp result into a robust decode win by
replacing the remaining generic Q4_K routed-down scalar-byte decoder with an
exact word-load kernel. Preserve the stock GGUF, numerical outputs, and all
rollback paths.

## Evidence

The current default reaches 70.54/70.44 t/s in interleaved comparison with
llama.cpp's 70.50/70.00 t/s. The remaining generic Q4_K down path costs about
0.785 ms/token and still uses scalar scale/nibble loads. The Q4_K mid work has
already proven the packed word decode against independent and generic-bitwise
oracles. Reusing that decoding in a separate down kernel is a small, bounded
experiment with enough potential to establish a robust cross-engine win.

## Goals and non-goals

- Add `kernel_qwen4_moe_down_q4k` for routed Q4_K, in_dim=512, out_dim=2048,
  T≤3, with the existing generic geometry and output layout.
- Preserve group/lane mapping, scale/min values, `(ds*q-dmin)*y`, per-lane
  accumulation, simd_sum, and partial outputs.
- Shared Q6_K slots use the existing generic dot; other shared types retain
  their existing fallback. No grouped/generic-kernel rewrite.
- No Q4_K mid promotion, NR/NSG change, K-split, external MTP, prefill,
  CUDA/ROCm, NAX, or multi-GPU change.
- No superiority claim from llama.cpp outliers and no production-readiness or
  exact-parity claim.

## Kernel and dispatch

Add a candidate enum/name after the Q4_K mid entry and a shape-aware predicate
`ds4_gpu_qwen4_moe_down_q4k_enabled(weight_type, in_dim, out_dim, n_tokens)`
with an Apple declaration and non-Apple inline zero fallback.

The initial default is off and `DS4_QWEN4_Q4K_DOWN=0|1` provides explicit A/B.
After acceptance, the no-override default is `ds4_gpu_device_is_m4_max()`;
explicit 0/1 remains device-independent.

The candidate uses the existing generic four-simdgroup/two-row geometry. For
each row and Q4_K block, use the already validated word decode: uint for
d/dmin, uint3 scales, uint2 packed nibbles, and float4 activation pairs. The
canonical `qwen4_q4k_ds_dmin_word` helper produces the same ds/dmin values.
Ascending elements use `(ds*q-dmin)*y` into one accumulator and the existing
simd_sum. Shared non-Q4_K slots keep `qwen4_row_dot` and the selected-expert
short-circuit behavior.

`ds4_gpu_qwen4_moe_down_tensor()` takes an additive candidate branch before the
existing generic dispatch. No bindings, geometry, or graph code change.

## Tests and numerical acceptance

Add an Apple-gated `test_moe_down_q4k_word()` with stock 2048x512, T=1/2/3,
Q6_K and Q8_0 shared fixtures, output reset, 16 sentinels, independent double
references, and generic-bitwise comparisons. Assert rejection for T=4, wrong
widths, and other routed types. The test initially fails because the predicate
is absent, then passes after implementation. Run the existing generic and
Q6_K-specialized down suites unchanged.

Capture fixed autoregressive logits and require all 248320 values byte-identical,
same token IDs and argmax 4105, KL 0, and maximum difference 0. Stop on any
change.

## Performance acceptance and rollback

- Capture ten-step generic/candidate profiles at 2048 and a final 50-step A/B.
- Run seven interleaved fresh-process ABBA pairs at 2048 and 8192 with 128
  generated tokens and identical prompts. `gen_steady_tps` is authoritative.
- Promote only if both medians improve by at least 1% and at least 6/7 pairs
  improve at each context. This threshold is fixed before measurement.
- Run three final default processes and fresh llama.cpp processes per context.
  Claim superiority only if the raw distributions and medians support it.
- If slower or numerically different, keep opt-in or remove;
  `DS4_QWEN4_Q4K_DOWN=0` restores the old kernel.

## Delivery

Export sequential patches with required trailers, update the ledger, and run
`ds4-check --model qwen35`. Run reconstructed native/frontend/session-state
suites, full static gate, portable shell suite, model-free Python with 100%
coverage, non-Apple fallback compile, and `ds4-eval` hard-smoke with regrade.
Run independent structural/correctness reviews, push the authorized branch, and
update draft PR #50 with fresh review evidence. Do not merge or mark ready.
