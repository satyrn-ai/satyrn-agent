# Qwen4 M4 Max MoE down+reduce fusion design

## Intent

Remove the decode partial-output round trip and separate reduce dispatch for
stock Qwen4 without changing any dot-product or reduction arithmetic. The final
50-step profile assigns approximately 0.65 ms to Q4_K down, 0.70 ms to Q6_K down,
and 0.42 ms to MoE reduce per token. This is a larger remaining lever than small
look-ahead changes.

## Current contract

Decode down writes `[T][9][2048]` partial rows. Reduce then evaluates routed
slots in order, adds the shared expert, writes `out`, and applies the result to
four hyper-connection streams in stream order. The fused kernel must reproduce
that exact sequence.

The existing Q4_K and Q6_K down paths already have generic-bitwise evidence.
Extract the Q6_K down body into an inline helper without arithmetic changes.
The fused kernel reuses the Q4_K/Q6_K helpers for routed slots and
`qwen4_row_dot()` for the shared slot. Existing down/reduce arithmetic is
unchanged.

**Status:** Rejected after exact implementation and profiling. All numerical tests and full-model logits passed, but fused NSG=4/8/16 were slower than separate down+reduce at 2048. The implementation was removed before publication and no default changed. Raw evidence is in `$E/performance/moe-down-reduce-fusion/profile-summary.json` and `geometry-summary.json`.

## Approaches

1. **Row-parallel fused down+reduce (recommended).** One simdgroup owns one
   output row and loops over the eight routed slots plus the shared slot. Every
   lane computes the dot and the broadcast simd reduction. All lanes evaluate
   the same routed/shared weighted-sum chain, then lane zero stores `out` and
   accumulates `R[s][d] += wgt[s]*acc` for four streams. This preserves reduce
   order without atomics or global sync.
2. **Atomic partial accumulation.** Rejected because scheduling changes
   floating-point addition order and cannot meet the bitwise gate.
3. **Keep partial down and reduce.** Retained as the rollback path and used if
   fusion loses the production gate.

## Selected design

Add `kernel_qwen4_moe_down_reduce_q4k` and
`kernel_qwen4_moe_down_reduce_q6k`. Both use the existing moe and reduce argument
structures. The grid is `(ceil(2048 / NSG), T)` with an initially fixed NSG=4.
Each threadgroup computes the four HC injection weights once, using the same
helper as reduce, before its slot loop.

Proposed host interfaces:

```c
int ds4_gpu_qwen4_moe_down_reduce_enabled(
    uint32_t weight_type, uint32_t in_dim, uint32_t out_dim,
    uint32_t n_tokens, uint32_t n_hc);
int ds4_gpu_qwen4_moe_down_reduce_tensor(
    ds4_gpu_tensor *out, ds4_gpu_tensor *R,
    const ds4_gpu_tensor *mid, const ds4_gpu_tensor *selected,
    const ds4_gpu_tensor *weights, const ds4_gpu_tensor *shared_gate,
    const ds4_gpu_tensor *inj,
    const void *model_map, uint64_t model_size, uint64_t down_offset,
    uint32_t weight_type, uint32_t n_total_expert, uint32_t n_tokens,
    uint32_t n_slots, uint32_t in_dim, uint32_t out_dim,
    uint64_t shared_down_offset, uint32_t shared_type);
```

The initial default is off. `DS4_QWEN4_MOE_DOWN_REDUCE=0|1` controls the fused
candidate. The public host wrapper rejects `n_slots != 8` and a missing shared
slot in addition to the shape predicate. Admission is limited to routed
Q4_K/Q6_K, `in_dim=512`, `out_dim=2048`, T=1/2/3, eight routed slots, one shared
slot, and four HC streams. Other shapes/backends retain separate down and reduce. On promotion the
default becomes M4-Max-only; explicit zero restores the currently promoted
separate Q4_K/Q6_K down kernels and reduce.

## Numerical gates

Add isolated tests with stock shapes and T=1/2/3 for both routed types. Include
Q6_K, Q8_0, and Q4_K shared weights where the existing down tests support them.
The oracle computes every dot and the complete reduce/HC update with independent
double-precision loops.

For each arm compare the fused candidate against the current promoted separate
implementation, with `DS4_QWEN4_Q4K_DOWN=1` and `DS4_QWEN4_Q6K_DOWN=1` explicitly
selected and an additional ambient-default arm on M4 Max:

- every `out` and R value byte-identical;
- output and R sentinels unchanged;
- unused partial storage unchanged;
- invalid negative or `==n_total_expert` selections contribute `weight*0`
  without a down-row read, rather than copying the existing out-of-bounds
  behavior;
- fixed autoregressive full-model logits: all 248,320 values byte-identical,
  identical token IDs, argmax 4105, KL 0, and maximum difference 0.

A candidate that differs from the current implementation is rejected rather
than justified as a new numerical approximation. Non-Apple inline fallbacks
return zero and compile with `-Werror`.

## Performance gates

First confirm through actual encoder names/grid/tpt that the candidate replaces
both down and reduce dispatches. Record fused per-layer totals and the separate
arm's Q4_K down, Q6_K down, and reduce totals for attribution. A single fused
encoder has no internal type/shared timing split. Recomputing four HC weights
per threadgroup is accepted overhead in the first candidate; a follow-up can
precompute them once per token if profiling shows it matters. Then run seven interleaved fresh-process ABBA pairs at 2048 and 8192 with 128
generated tokens and no profiling environment. Promote only with at least 1%
median improvement and 6/7 pair wins at each context. A fused-kernel profile win
without production wins is insufficient.

After promotion, repeat fixed logits at the final default and run fresh pinned
llama.cpp interleaved comparisons. Robust 2048 superiority requires supportive
pair distributions, not just a higher median. Run the complete native/static/
shell/Python gates, ds4-eval/regrade, independent reviews, and the draft PR
review loop. Preserve the approved backend-aware parity policy and external-MTP
non-goal.
