# Bonsai 2.5 27B Metal decode throughput

| | |
| --- | --- |
| Date | 2026-12-05 |
| Status | Delivered; recorded M6 gates pass |
| Scope | Metal Q2_0/PQ2_0 decode and short verify only; prefill and CUDA unchanged |
| Stacked on | `feat/bonsai-2-5-27b-metal-perf` (PR #52) |

*Historical pre-stack numbering: the patch appended after `0032` below is
`0089` in the current series. `0032` is `0088`, `0033` is `0089`, and the
removed `0034` fp16 experiment has been replaced by the shared-validation
follow-up `0090`.*

## 1. Intent

After prefill tiling (PR #52), decode is the remaining gap against llama.cpp on
the same M6 Mac mini with the same PQ2_0 artifact: 3.55 tokens/s against
llama.cpp's 16.38 tokens/s. The goal is to close that gap without touching the
recorded numerical contract.

## 2. Root cause

`kernel_bonsai25_q2_0` (`metal/bonsai25.metal:158-187`) decodes each 2-bit weight to
a float and multiplies it into eight independent scalar accumulators, one per
token. Per 32-value half-block it does 32 decodes and up to 256 multiplies per
row, and it re-reads `x` for every row and every token.

The PrismML llama.cpp PQ2_0 decode kernel instead collapses each 16-activation
group once into base-4 coefficients (`sumy` and `yl[16]`), then evaluates every
weight row as a sign-weighted sum of those coefficients (`q2_dot_coeffs`,
`ggml/src/ggml-metal/kernels/mul_mv.metal:1287-1305`). The per-block work
becomes four byte loads, three `floor` extractions, and a fixed number of
multiply-adds, with no per-element weight multiplication. The same coefficient
trick generalizes to several token columns at once
(`pq2_0_dot_multicol` at `:1308-1335`).

This is an arithmetic identity over the same 2-bit codes, not a precision
change: the weights stay ternary and the activations stay fp32.

## 3. Design

Add a coefficient-based Bonsai Metal kernel that computes
`out[t][row] = sum_k w[row][k] * x[t][k]` using the same base-4 collapse as
llama.cpp's PQ2_0 decode, covering both group-64 Q2_0 and group-128 PQ2_0 and
supporting T = 1..8 so decode and two/three-row MTP verification both use it.
Keep the current scalar kernel available behind an environment switch for A/B
comparison. Do not change the prefill path added by PR #52.

Delivered as a patch appended after `0032` and reconstructed with
`tools/ds4-sync.sh`.

## 4. Constraints and non-goals

- No change to any recorded reference value, token sequence, or tolerance.
- No change to CUDA sources.
- The existing oracle, live, and Satyrn gates must pass with the new kernel.
- Throughput is reported, not asserted.
- No fp16 rounding of activations is introduced.

## 5. Validation

Extend `tests/test_bonsai25_metal.c` so the coefficient kernel is checked
against the same double-precision references at T = 1..8 and the recorded
widths, including fault-injection cases that must still fail when a sign or
group is corrupted. Then re-run `tests/test_bonsai25_mtp_metal`, the pinned
live harness, and the Satyrn Bonsai acceptance on the M6.

Measure decode tokens/s on the M6 and on the Mac Studio, before and after, in
fresh processes with the same prompts used for PR #52, and record the
llama.cpp M6 numbers (16.38 tok/s) alongside them.

## 6. Builder discretion

The exact coefficient layout, number of rows per lane, and how many token
columns one threadgroup handles are the builder's, as long as the oracle and
live gates hold and the scalar kernel remains reachable for A/B.
