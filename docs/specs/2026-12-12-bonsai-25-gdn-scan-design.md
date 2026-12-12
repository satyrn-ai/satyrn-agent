# Bonsai 2.5 eight-lane GDN scan design

## Intent

Optimize the recurrent GDN scan without changing its state layout, arithmetic,
public API, or surrounding GDN stages. The primary target is Bonsai's four-row
MTP verify scan. Ordinary one-row decode uses the same candidate kernel but is
enabled only if its own measurements justify it.

This is the next bounded experiment after the fused convolution/prep design was
rejected. That experiment passed correctness but missed both standalone timing
gates and regressed verify, so native returned to `d11f7669` without a production
change.

## Measured basis and provenance

The latest grouped traces attributed `6.593 ms` to MTP-off `gdn_scan` and
`9.725 ms` to one-/four-row scans with three drafts. These are aggregate costs,
not measured PrismML deficits for the scan alone. A fresh standalone comparison
is therefore part of the experiment.

PrismML commit `41c86f7d6d0ab27c5d0529958d7ee7aa3091309f` contains
`gated_delta_net_l8v_cuda` in `ggml/src/ggml-cuda/gated_delta_net_l8.cuh`.
It assigns one state column to each eight-lane group and preserves its original
32-lane reduction tree. Its documented H200 result was about `1.219x` for
8-16-token isolated verification shapes, with weaker model-level results. That
is evidence for a bounded experiment, not a promised Bonsai T=4 result.

PrismML attributes its kernel to ArthurOstapenko's Yukon CUDA engine, revision
`36c95362b23b83724503fef4e88e61d748f9355f`. Preserve that provenance and the
upstream MIT notice in native `third_party/yukon-cudafast/LICENSE`. The DS4
implementation must use DS4's different lane-to-row mapping and arithmetic; a
source copy would not be byte-exact.

## Goals

- Reduce standalone `D=128`, `Hk=16`, `Hv=48`, verify `T=4` scan time.
- Measure the same candidate on ordinary `T=1` and enable it only on a strict
  standalone win.
- Preserve output, recurrent state, optional snapshots, guard bytes, and all
  existing public entry semantics byte for byte.
- Keep a runtime fallback to the existing kernel for correctness isolation and
  production debugging.
- Export only a measured, reviewed improvement.

## Non-goals and anti-goals

- Do not change convolution, prep, alpha/beta projection, output normalization,
  history commit, commit replay, or DFlash control flow.
- Do not change state layout, token order, decay/update order, output scaling,
  or floating-point precision.
- Do not adopt BF16 residuals, MMA, L8P prefill, lazy state, or CUDA graphs.
- Do not specialize D=32/64/96, ordinary T>1, or verify shapes other than T=4.
- Do not add a public tensor entry or an Apple/Metal call site.
- Do not close issue 59 without the full end-to-end targets.

## Approaches

### Selected: DS4-order eight-lane scan

Use four warps per 128-thread block. Each warp handles four value columns, with
one eight-lane group per column. Each lane owns the work of four old DS4 lanes.
This reduces each 32-lane reduction to an eight-lane reduction while preserving
the exact old addition tree. Stage K rows in shared memory, retain state in
registers, and stage the small output tile for coalesced writes.

The verify dispatch is the primary experiment because old verify ROWS=4 and the
candidate both use 16 state registers per lane and eight blocks per head. The
ordinary candidate uses more registers per lane and fewer blocks than old
ROWS=1, so it has an independent dispatch gate.

### Alternative: retain 32 lanes and only vectorize

Float4 loads and fewer instructions would be a smaller change, but would retain
all full-warp reductions and the old work mapping. Keep this as a fallback only
if the eight-lane experiment fails; do not combine both approaches in one stage.

### Rejected: copy PrismML's L8 mapping directly

PrismML's old lanes own strided rows, while DS4's old lane owns four contiguous
rows. Copying PrismML's state indices would regroup different partial sums and
can change bytes despite using the same shuffle distances.

### Rejected: MMA or BF16 chunk scan

The longer-token MMA kernel changes the numerical representation and recurrence
structure. It is not a byte-exact replacement for the one-/four-row target.

## Implementation design

### 1. Add `gdn_scan_l8<WRITE>` for D=128

Keep the existing `gdn_scan<ROWS,D,WRITE>` kernel unchanged as the generic and
reference path. Add a separate kernel with a distinct CUPTI name.

For a warp, let `group=lane/4` in the old ROWS=4 layout be replaced by
`group=lane/8`, `n=lane%8`, and `column=warp*4+group+blockIdx.x*16`.
The new lane `n` owns old lanes `n+8*m`, `m=0..3`. For each old lane it owns
four contiguous key rows:

```text
key_row(m,i) = 4*(n+8*m)+i = 4*n+32*m+i,  i=0..3
```

Each lane therefore holds `s[4][4]`: 16 floats for one value column. Load and
store aligned groups of four with float4 where possible. Launch eight blocks
per value head (`D/16`) and 128 threads per block.

Stage each token's 128 K values in shared memory in `[m][n][i]` order so the
inner loop reads aligned float4 values. Q can be read as aligned float4 global
loads. Keep only the current K/Q float4 and four partial reductions live at
once rather than materializing all 16 K and 16 Q registers. Stage at most four
rows of 16 outputs and write them coalesced after the recurrence. Use ordinary
CUDA loads and shuffle instructions, not PrismML's inline `cp.async` assembly.
Use `__launch_bounds__(128)`, without PrismML's occupancy clamp; inspect register
count and spills in the build evidence.

### 2. Reproduce DS4's exact reduction tree

For each token and value column, process each `m` in ascending order and each
`i` in ascending order. Preserve these statements and their contraction
opportunities:

```c
s[m][i] *= decay;
u += s[m][i] * k;
...
s[m][i] += k * delta;
o += s[m][i] * q;
```

Let `p[m]` be the partial sum from old lane `n+8*m`. Reduce it as:

```c
x = __fadd_rn(__fadd_rn(p[0], p[2]), __fadd_rn(p[1], p[3]));
for (offset = 4; offset > 0; offset >>= 1)
    x = __fadd_rn(x, __shfl_xor_sync(0xffffffff, x, offset));
```

The first expression reproduces old shuffle distances 16 and 8:
`(old_n+old_(n+16))+(old_(n+8)+old_(n+24))`. The remaining shuffles reproduce
old distances 4, 2, and 1. Compute `delta=(v-x)*beta` only after the first
reduction, and compute output only after the state update. Do not replace the
two state operations with PrismML's single `decay*s+k*delta` expression.

Snapshot writes remain after the requested token and before the next token.
`WRITE=false` performs no final state write. Verify also leaves the input state
untouched. Guard and sentinel bytes are part of the contract.

### 3. Dispatch narrowly and retain the old entry behavior

Do not change public signatures. In `ds4_gpu_qwen4_gdn_scan_tensor`, select L8
only when all of these hold:

- `D==128` and `T==1`;
- `DS4_QWEN4_NO_GDN_L8` and `DS4_QWEN4_NO_GDN_L8_ORDINARY` are unset;
- state, QKV, and any non-null snapshot pointers are 16-byte aligned.

In `ds4_gpu_qwen35_gdn_scan_verify_tensor`, select L8 only for `D==128`, `T==4`,
the global environment fallback unset, and aligned state/QKV pointers. Verify
promotion does not depend on ordinary promotion. All other shapes and unaligned
inputs use the existing kernel. Evaluate the environment switches on each
dispatch, as for existing debug fallbacks, so an oracle can interleave old and
new calls. The global switch disables both candidates; the ordinary switch
allows verify-only live acceptance in the same binary.

The measurement build enables both candidates from the outset. Promotion is an
export decision, not a runtime condition that prevents measuring ordinary. If
ordinary fails a gate, remove its L8 dispatch and ordinary-only switch from the
exported source while retaining the verified L8 kernel for verify. If ordinary
passes, export both dispatches and both fallback controls.

No ds4.c graph rewrite is needed: existing public calls dispatch internally.
No Apple preprocessing change is needed because there is no new public symbol.

## Numerical and dispatch verification

Write focused failing oracles before changing production dispatch. Use the same
public entries with and without `DS4_QWEN4_NO_GDN_L8`.

In `test_qwen4_kernels.c`, cover ordinary D=128 T=1 with no snapshots, one
snapshot, two snapshots, zero rows, mixed-magnitude values that expose reduction
order, final-state bytes, output bytes, and guards. Confirm D=64, T=2, unaligned,
and environment-forced calls retain the old kernel.

In `test_bonsai25_cuda.c`, cover D=128 T=4 verify with mixed-magnitude inputs,
output equality, a byte-identical input state, and guards. Retain existing
verify and commit-replay comparisons. Include D=64 and T!=4 fallback coverage.

CUPTI dispatch checks must show `gdn_scan_l8` only on promoted eligible calls
and `gdn_scan` on fallback calls. Run deliberate wrong-lane-grouping and
reduction-order mutations; each must fail the byte oracle. Run focused tests
under compute-sanitizer/memcheck, then the Bonsai graph, recurrent, attention,
host, and model-backed MTP suites plus generic Qwen regressions. Ordinary graph
replay counts must remain valid and verify must capture no GDN graph.

## Standalone performance contract

Use an ignored evidence harness that calls the real public entries at
`Hk=16,Hv=48,D=128`, with separate old/new state and output buffers. Collect
CUPTI kernel durations for old `gdn_scan` and new `gdn_scan_l8`; do not time a
host wrapper or include other GDN kernels. Use at least nine warmups per arm and
21 measured pairs per shape, alternate which arm runs first, and reset state so
both arms see identical inputs. Save raw durations and environment metadata.

Calculate the ratio of arithmetic mean new/old durations and a deterministic
95% paired-bootstrap upper confidence bound for that ratio (seed 59, 10,000
resamples). Apply these rules independently:

1. **Verify T=4:** require mean ratio at most `0.90` and upper bound below
   `1.0`. If this fails, reject the stage, preserve evidence, and export nothing.
2. **Ordinary T=1:** enable production dispatch only if mean ratio is at most
   `0.95` and upper bound below `1.0`. Otherwise retain L8 for verify only and
   leave ordinary on the old kernel.
3. Report ordinary T=2 as an unchanged-fallback timing check; it has no
   promotion gate and must not be dispatched to L8.

A verify-only result is a valid bounded stage, but must be described as MTP-only
and must not claim an MTP-off kernel improvement.

## Live acceptance, rejection, and export

For every promoted dispatch, run five fresh paired old/new live runs with three
drafts, and also with MTP off when ordinary is promoted. Alternate run order.
Require exact five-prompt tokens, valid log-probability bounds, unchanged MTP
counters, and an improved fresh median in each affected mode. Report historical
baselines `83.641 tok/s` off and `159.681 tok/s` with three drafts, but use the
fresh paired comparison for promotion. A verify-only stage needs the three-draft
live win plus an MTP-off correctness regression, not an MTP-off speed claim.

If ordinary passes standalone but not live acceptance, disable only ordinary
and repeat the affected verification. If verify fails standalone or live
acceptance, revert the native experiment and record the negative result. Do not
use corpus timing to waive a standalone failure.

Issue 59 remains open unless fresh full-corpus medians reach at least `100.39`
tok/s off and `176.71 tok/s` with three drafts. Report variance and the remaining
gap even after a passing stage.

Export one native change as patch `0050` with complete provenance only after all
applicable gates and fresh review pass. Reconstruct from a pristine native tree,
rerun focused checks, and make one outer Conventional Commit. Do not push or
open a PR.

## Builder decisions

- The initial implementation uses static shared K/output tiles for a maximum of
  four tokens; no dynamic shared-memory or `cp.async` path is needed.
- The builder may choose scalar staging if a compiler alignment proof prevents
  float4 K staging, provided bytes and dispatch eligibility remain unchanged.
- Keep generic-kernel source unchanged so its oracle and fallback remain stable.
- The performance analyzer belongs in the ignored evidence directory, not in
  production code or the installed test suite.

## Final outcome (2026-12-12)

The stage exports verify-only L8 in native commit
`d43024a308dd7e597b759bac33ceaf24439be115` and patch `0050`. Ordinary L8 is
absent from the final source, together with `DS4_QWEN4_NO_GDN_L8_ORDINARY`.
The global fallback and old generic scan remain.

Both standalone gates pass. Ordinary has mean ratio `0.839624` and upper bound
`0.894481`. Verify has mean ratio `0.575231` and upper bound `0.616944`. The
normative run used nine warmups, 21 pairs, `random.Random(59)`, 10,000 paired
resamples, and sorted element 9499. The descriptive T=2 fallback check reports
`8545.524/8519.667 ns` old/new means, ratio `0.996974`, and upper bound
`1.007021`. Both arms use `gdn_scan`, and no promotion threshold applies.

Live A/B with three drafts passes with medians `120.676` to `133.393` tok/s.
Ordinary A/C with MTP off passes with medians `67.002` to `67.973` tok/s.
Ordinary B/C with three drafts fails with medians `128.894` to `124.430` tok/s.
The design therefore requires ordinary removal despite its two earlier passes.
All live runs have exact tokens, valid log-probability bounds, and stable
counters. The final verify-only source also passes the MTP-off correctness
regression.

Focused bytes, mutations, dispatch, graph, MTP, generic Qwen, memcheck, export,
reconstruction, and outer gates pass. Both focused fixtures also pass from the
pristine reconstruction. The full Qwen4 CUDA binary has a pre-existing GEMV
tolerance failure. Exact parent `d11f7669` reproduces the
same values. Apple preprocessing excludes all L8 symbols. No macOS run is
claimed. The final re-review found no Critical or Important issues and approved
the outer commit. Independent unaligned-output and unaligned-state cases remain
an optional coverage gap.

Issue 59 remains open because the fresh distributions do not reach the full
`100.39/176.71 tok/s` targets. The accepted claim is limited to four-row verify
on the measured RTX 3090 setup.
