# Qwen4-35B M4 HC BF16 Decode GEMV Design

Date: 2026-12-05
Branch: `feat/qwen4-35b-ds4`

## Intent

Reduce ordinary Qwen4 decode time by increasing row-level parallelism in the
stock BF16 hyper-connection low-rank down projection. Do not change the GGUF,
other quantizations, K-dimension reduction order, prefill dispatch, or external
MTP behavior.

## Evidence

The validated decode timeline assigns about 4.2 ms/token to
`kernel_qwen4_multi_gemv`. Most of that work is the repeated HC low-rank down
projection with `in_dim=8192` and `out_rows=256`: attention HC, FFN HC, and the
final output HC mixer. BF16 gate-mix, attention multi-output K/V/indexer
projections, MoE, GDN, and the Q6_K output head are separate.

The current `kernel_qwen4_multi_gemv` uses four simdgroups per threadgroup and
two rows per simdgroup. The stock 256-row projection therefore occupies 32
threadgroups/128 simdgroups, with each simdgroup evaluating two complete row
dots serially. A one-row-per-simdgroup dispatch can use 64 threadgroups/256
simdgroups without changing arithmetic.

By grid, HC down accounts for **3.7764 ms/token**, while attention's separate
four-output `208x1x1` calls account for 0.4174 ms. An ideal 2x HC-down speedup
would save 1.888 ms, about 10% more ordinary decode throughput. The 5% promotion
gate therefore requires roughly half of the ideal row-parallel gain.

## Goals

- Add an opt-in BF16-specific single-projection decode kernel.
- Preserve the exact `qwen4_row_dot()` call, input offsets, lane map, and
  accumulation order, so candidate and generic outputs are bitwise identical.
- Double row-level parallelism for the stock HC shape.
- Prove the change with independent and generic-bitwise tests, fixed full-model
  logits, and seven interleaved ABBA benchmark pairs at 2048 and 8192.
- Promote the default only on M4 Max if every numerical and performance gate
  passes.

## Non-goals

- No K-split, BF16 MMA, prefill, attention multi-output, gate-mix, MoE, GDN,
  output-head, CUDA/ROCm, NAX, external-MTP, or multi-GPU changes.
- No numerical reassociation, activation precision change, or GGUF conversion.
- No claim of llama.cpp parity, exact chat parity, or production readiness.

## Approaches

1. **One BF16 row per simdgroup (selected).** Same arithmetic and more row
   parallelism. This is the only approach that directly addresses the measured
   serialization without changing reduction grouping.
2. K-split BF16 matvec. Rejected for this experiment because partial-sum
   regrouping risks the numerical gate.
3. Dense BF16 MMA. Rejected because it changes arithmetic and targets the
   prefill path rather than exact one-row decode.

## Kernel and dispatch

Add `kernel_qwen4_bf16_gemv` beside `kernel_qwen4_multi_gemv`, with an appended
host enum/name entry. It accepts the same argument/buffer layout but uses only
`w0`, `o0`, and the first input. For each token:

- `row = tgpig.x * 4 + sgitg`;
- return when `row >= out_rows[0]` or the token is out of range;
- call `qwen4_row_dot(w0 + row * row_bytes[0], xt, args.types[0], in_dim, tiisg)`;
- write only `o0[token * out_rows[0] + row]` when `tiisg == 0`.

Use the existing four-simdgroup/128-thread threadgroup and grid
`(ceil(out_rows/4), n_tokens, 1)`. This is the same total per-lane work and
reduction sequence as the generic kernel, but one row per simdgroup.

`ds4_gpu_qwen4_multi_gemv_tensor()` selects it only when all of these hold:

- `n_out == 1`;
- `types[0] == DS4_TENSOR_BF16`;
- `in_dim == 8192`;
- `out_rows[0] == 256`;
- `n_tokens <= 3`, so ordinary decode and the exact three-row verify path are
  covered while prefill and larger batches keep their current dispatch;
- `ds4_gpu_qwen4_bf16_gemv_enabled(n_out, type, in_dim, out_rows, n_tokens)`
  is true.

All other shapes and projections retain the generic multi-GEMV kernel. Add the
shape-aware predicate with an Apple declaration and a non-Apple inline zero
fallback, using `DS4_QWEN4_BF16_GEMV=0|1` for explicit A/B. The initial default
is off everywhere. After acceptance, the no-override default is
`ds4_gpu_device_is_m4_max()`; explicit 0/1 continues to work independently of
the device default. The promotion patch also adds the device-relative default
test, so the initial opt-in patch and the promotion patch have distinct,
correct expectations.

## Tests and numerical acceptance

Add `test_bf16_gemv_rows()` to `tests/test_qwen4_kernels.c`, Apple-gated. Use an
independent double-precision BF16 reference, random inputs, and 16 output
sentinels at the stock shape. Exercise T=1, T=2, and T=3. Reset the entire
output between arms, require both independent-reference and generic-bitwise
checks, and verify env=0/1. Assert the shape-aware predicate for the stock
case and for rejected `out_rows=255`, `in_dim=4096`, `n_out=2`, other weight
types, and T=4; every rejected case retains generic dispatch. The default
device assertion is added only with the promotion patch.

The initial test fails because the predicate does not exist. The implementation
then passes stock, ragged-fallback, output-guard, and override tests. Capture
ordinary autoregressive logits with env=0/1 and require all 248320 values to be
bitwise identical, argmax 4105, KL 0, and maximum difference 0. Any nonzero
change stops promotion and requires isolation.

## Performance acceptance and rollback

- Reprofile 50 decode steps at 2048 and report generic vs candidate encoder
  time separately from production throughput. Update the evidence-side stage
  map to recognize `kernel_qwen4_bf16_gemv` in the existing HC positions while
  retaining the strict unknown-record rejection gate.
- Run seven interleaved fresh-process ABBA pairs at each context with one
  binary, identical prompts, and 128 generated tokens.
- Use `gen_steady_tps` as the authoritative column. Promote only if both
  medians improve by at least 5% and at least 6/7 pairs improve at each
  context.
- Keep the previous path available with `DS4_QWEN4_BF16_GEMV=0`. A slower,
  mixed, or numerically different result remains opt-in or is removed.
- Do not change the default on other devices. The PR stays draft while exact
  64-token llama.cpp parity remains failed.

## Delivery

Use test-first scratch commits, export sequential patches through
`ds4-export`, update the patch ledger, and reconstruct with
`ds4-check --model qwen35`. Run reconstructed native/frontend/session-state
suites, full static gate, portable shell suite, model-free Python with 100%
coverage, non-Apple fallback compile, and `ds4-eval` hard-smoke with regrade.
Run structural and correctness reviews, then push the authorized branch and
update draft PR #50 with fresh review evidence. Do not merge or mark ready.
