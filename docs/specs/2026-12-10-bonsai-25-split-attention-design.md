# Bonsai 2.5 split-key grouped CUDA attention design

Status: implemented and measured; strict attention gates pass, issue 59 remains open.

## Intent

Reduce Bonsai 2.5 short-row attention latency below the pinned PrismML means
without changing model behavior. This stage replaces the failed dispatch-only
experiment with split-key execution of DS4's existing `attention_group` tile
and its existing `attn_merge` reduction.

## Measured problem

The failed stage established that the existing tile is numerically suitable but
not fast enough when run once per KV head:

- DS4 one row: four 256-thread blocks, mean **13.468 µs**; limit **11.085 µs**.
- DS4 four rows: four blocks per row, mean **13.438 µs**; limit **12.638 µs**.
- PrismML one row: 32 two-warp blocks plus fixup, means **9.128 + 1.957 =
  11.085 µs**.
- PrismML four rows: the same split/fixup structure, means **10.475 + 2.163 =
  12.638 µs**.

DS4 therefore lacks key parallelism at the production short-row shapes. Merely
routing those shapes to the unsplit tile cannot meet the gate.

## Goals

- Split the existing grouped tensor-core tile over contiguous key ranges.
- Reuse the existing partial layout and `attn_merge` normalization and gate.
- Cover dense trunk attention and built-in NextN attention for one through
  eight rows.
- Preserve the tile's half-plus-residual Q and probability products.
- Beat both strict PrismML attention-only means, including DS4's merge pass.
- Preserve exact decode tokens, selected-log-probability bounds, MTP counters,
  and all existing fallback behavior.

## Non-goals and anti-goals

- Do not port PrismML flash attention or adopt its numerics.
- Do not change generic Qwen attention dispatch or other model families.
- Do not replace the grouped tile with the slower scalar attention kernel.
- Do not relax numerical or performance tolerances to retain the stage.
- Do not add an autotuning setting, environment knob, or persistent workspace.

## Approaches

### Selected: split-key grouped tile plus existing merge

Launch `attention_group` with grid `(Hkv, T, splits)`. Each block handles a
contiguous key range and writes an unnormalized partial result. `attn_merge`
combines the ranges and applies the output gate. This directly addresses the
measured parallelism gap while reusing DS4's production arithmetic and
reduction code.

### Rejected: compact two-warp unsplit tile

A two-warp, eight-row-padded tile could reduce synchronization and padding, but
would still run only four blocks at one row and process every key serially. It
is a larger rewrite with a less direct answer to the measured problem.

### Rejected: dispatch-only use of the existing tile

This was implemented and measured in the previous stage. It passed numerical
and dispatch checks but missed both strict performance limits, so the native
experiment was reverted.

## Implementation design

### 1. Extend `attention_group` with an optional split-key contract

Keep the current unsplit behavior for existing callers. Add partial-output,
split-count, and keys-per-split parameters and use `blockIdx.z` as the split
index. For a split, clamp the row's valid key count to
`[split * per, min(n, (split + 1) * per))`; selection indices remain global key
indices. The 32-key tile loop, residual products, online softmax, masking, and
sparse behavior remain unchanged inside that range.

For an unsplit launch, write the gated final output exactly as today. For a
split launch, write the existing layout at
`(((t * H + h) * splits + split) * (D + 2))`:

- element 0: the split's running maximum;
- element 1: the split's unnormalized denominator;
- elements 2 through `D + 1`: the unnormalized accumulator.

Do not divide or apply the gate in a partial block. Empty splits write a very
negative maximum, zero denominator, and zero accumulators so the existing merge
ignores them. After the grouped launches, call `attn_merge` once with the same
split count. No new reduction kernel is needed.

### 2. Use up to eight contiguous splits for eligible short rows

For a short-row grouped call, use `min(8, keys)` splits and
`ceil(keys / splits)` keys per split. Eight splits mirrors the measured
PrismML launch shape; contiguous ranges preserve DS4's existing partial
contract. A one-split call writes final output directly and does not require a
merge. Sparse rows with zero valid selections remain valid through the empty
partial contract even when the selected-key stride creates multiple splits.

The generic large-row grouped route remains unsplit. If architecture, quality
mode, diagnostic override, alignment, dimension, or head-ratio checks make the
grouped tile ineligible, preserve each dense caller's old scalar policy
separately from grouped scratch: split scalar fallback for trunk rows 1-2, and
unsplit scalar fallback for trunk rows 3-8 and every built-in NextN row.

Compute the split ceiling with 64-bit host arithmetic. The dense short entry
refuses key counts above `INT32_MAX`; below that bound, all 32-bit split
endpoints and tile offsets are representable. Keep the device tile loop 32-bit
to avoid adding arithmetic to the measured kernel.

### 3. Keep the optimization behind a dense Qwen3.5 entry

Use a shared internal dispatch helper with a Qwen3.5-only short-row opt-in.
Expose a dense Qwen3.5 decode-attention entry that accepts partial scratch and
a separate scalar-fallback split flag; keep
`ds4_gpu_qwen4_attn_decode_tensor` and generic Qwen behavior unchanged. Only
CUDA calls the new entry. Metal retains the old generic trunk and NextN calls,
so shared `ds4.c` introduces no unresolved CUDA-only symbol on Darwin.

In `qwen35_graph_attention`, call the Qwen3.5 entry for `T <= 8` and retain the
FA entry for larger batches. Pass `g->attn_part` for every eligible short-row
call rather than only one and two rows. In `builtin_mtp_forward_rows`, call the
same entry with `g->attn_part` so built-in NextN receives the same split-key
path. The same decode stream orders scratch use; no additional synchronization
is needed.

### 4. Reuse the existing maximum-split scratch sizing

`ds4_gpu_qwen4_attn_part_floats` already sizes 64 splits per head. Change only
the Qwen3.5 graph allocation from three rows to eight rows. Generic graph
allocations remain three rows. The new path uses at most eight of the allocated
64 split slots and validates the actual required bytes before launch.

This adds about 7.9 MB (7.56 MiB) to the Qwen3.5 graph scratch while avoiding
a second scratch-size ABI. Partial contents remain call-local and require no host
initialization.

## Numerical and dispatch verification

Add a production-shape oracle for `H=24`, `Hkv=4`, `D=256`, and six query heads
per KV head. Cover every row count from one through eight; one-key and
split-boundary cases; the measured 64-, 65-, 96-, and 127-key shapes; empty
row/split cases; and partial-buffer bounds. Compare against the independent
double oracle without relaxed tolerances. Require byte equality with the exact
old generic calls for both trunk and NextN fallback policies at every row
count. Add near-`UINT32_MAX` refusal checks that leave output untouched. Check
final gated outputs and ensure multi-split execution actually occurs.

Run the Bonsai CUDA, Qwen attention, and model-backed built-in MTP suites.
CUPTI must show split `attention_group` launches and one matching `attn_merge`
for each eligible multi-split trunk and NextN call. Generic Qwen tests must
remain unchanged and pass. Run compute-sanitizer on the focused native path.

## Performance and live acceptance

Measure warm standalone GPU time for the complete short-row operation:
`attention_group` plus `attn_merge`, excluding setup and validation. Use fresh
interleaved samples at the production shapes. Retain the stage only when:

1. one-row mean is at most **11.085 µs**;
2. four-row mean is at most **12.638 µs**;
3. both means also improve over the failed unsplit results;
4. fresh live MTP-off and three-draft decode medians improve over their current
   baselines;
5. exact tokens, selected-log-probability bounds, MTP counters, sanitizer runs,
   and regression suites pass; and
6. patch export and fresh patch reconstruction pass.

Do not use full-corpus timing to waive a standalone failure. If either strict
attention gate fails, stop, record the negative result, and revert the native
experiment rather than expanding the stage again.

Issue 59 remains open unless fresh full-corpus medians reach at least **100.39
tok/s** with MTP off and **176.71 tok/s** with three drafts. Report any
remaining end-to-end gap even if this stage passes.

## Builder decisions

- Use eight splits as a fixed implementation choice, not a runtime setting.
- Reuse the maximum-64-split scratch ABI despite its modest extra allocation.
- Keep the existing merge arithmetic and gate instead of fusing a new epilogue.
- Keep this as a dense Qwen3.5 dispatch optimization; generic sparse dispatch
  is covered only by kernel-level regression tests, not newly enabled.

## Implementation result

Native commit `d11f7669010b7ffefe421455d38547329795fc7e` implements this
design and exports as patch `0049`. The final strict grouped-plus-merge means
are `10.802063 µs` for one row and `12.626063 µs` for four rows, passing both
PrismML limits and improving over the failed unsplit means. Twenty oracle
cases, byte-exact trunk and NextN fallback policies, live dispatch, two
memcheck runs, patch reconstruction, CPU and `sm_86` builds, and outer
regression gates pass.

Twelve benchmark executions plus two post-review full-corpus runs preserve
exact tokens and log-probability bounds with stable MTP counters. Decode
medians improve to `83.641 tok/s` off and `159.681 tok/s` on, leaving gaps of
`16.749` and `17.029 tok/s` to the full targets. Issue 59 therefore remains
open. Complete evidence is in
`docs/reports/bonsai-2-5-27b-validation.md` under "Split-key grouped attention
(2026-12-11)".
