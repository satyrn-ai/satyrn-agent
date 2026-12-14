# Bonsai 2.5 kernel-time design

Stage after `docs/specs/2026-12-12-bonsai-25-decode-step-overhead-design.md`.
That stage removed host overhead. This one targets kernel time, which is now the
whole budget.

## Evidence

Decode-window trace on exported head `d9cf042`, MTP off, per token:

| Family | ms/token | Share |
|---|---:|---:|
| PTQ1_0 product | 7.52 | 74 % |
| FWHT / Q8 producer | 1.00 | 10 % |
| GDN (conv, prep, scan, out) | 0.80 | 8 % |
| RMSNorm | 0.37 | 4 % |
| other | 0.32 | 3 % |
| attention | 0.22 | 2 % |
| **total kernel** | **10.23** | |

The model file is 6.23 GB. Every decode token reads all of it once, so the
roofline is fixed:

- at the RTX 3090's 936 GB/s, one full weight read takes **6.66 ms/token**, a
  ceiling of **150.2 tok/s**;
- the product kernel alone is at **829 GB/s, 88 % of peak** — it has about
  0.86 ms/token of headroom at best;
- the rest of the token runs at 609 GB/s overall, so the remaining 12 % of
  bandwidth plus the non-bandwidth-bound kernels are where the target lives.

Target `100.39` tok/s is 9.961 ms/token, or 625 GB/s across the token. That is
reachable only if the product stays near the roofline and the other 2.71
ms/token of kernel time comes down.

## Correction (second, replacing the first)

The first accounting pass reported 0.81 GB/token and I wrote that decode read
only routed experts. That was wrong: the model is dense (65 blocks, 5120 wide,
17408 feed-forward) and the counters sit in the per-call wrapper, which captured
decode graphs bypass on replay. With graphs off, where every launch is counted:

| Measure | Per token |
|---|---:|
| PTQ1_0 product weight bytes | 5.38 GB |
| All accounted weight bytes | 6.26 GB |
| Decode time | 12.2 ms |
| Achieved bandwidth | 528 GB/s (56 % of peak) |
| Product-only bandwidth | 717 GB/s (77 % of peak) |

So the original roofline holds in shape: about 5.4 GB per token, a 5.7 ms floor
at the 3090's 936 GB/s, a ceiling near 175 tok/s, and `100.39` tok/s needs
539 GB/s, or 58 % of peak. The kernel is at 47 %, so the target is a bandwidth
and efficiency question after all - just a 12 % gap, not the 88 % the first
draft claimed.

Any accounting that runs against captured graphs must count bytes at capture and
multiply by replays, or be measured with graphs off. Recorded here so the next
reader does not repeat the 0.81 GB mistake.

## Work items

### 1. Per-kernel bandwidth accounting

Before any optimisation, attribute bytes to kernels. Add a decode-mode byte
counter to the tensor entries that read weights, so each family reports achieved
GB/s beside its time. Without this, "the product is at 88 % of peak" is an
average over differently shaped calls and cannot direct work.

Gate: a fixture that asserts the accounting reconciles with the model map (sum
of accounted weight bytes over one decode step equals the trunk layer byte
total), and the trace reports GB/s per family.

### 2. PTQ1_0 product: close the last 12 %

At 829 GB/s the remaining gain is bounded by 0.86 ms/token. Candidate causes,
cheapest first:

- read granularity: confirm every thread issues 128-bit loads over the 24-byte
  trit block plus its fp16 scale, with no partially consumed sector;
- CTA count: one CTA per output row leaves waves shorter than the SM count on
  small `out_rows`; check the tail wave for each projection shape;
- row reuse: gate and up read the same activation row and different weights, so
  weights are read once - verify no path reads a weight row twice;
- L2 residency: the 6.23 GB map cannot be cached, so any second read is a full
  miss; the byte accounting from item 1 proves it either way.

Gate: a replay-versus-eager byte-identical fixture on the existing harness, plus
interleaved A/B decoding with the measurement protocol below. Accept only if the
product's measured GB/s rises and decode medians improve.

### 3. FWHT / Q8 producer

1.00 ms/token for activations that total a few megabytes is compute, not
traffic: the butterfly and the planar Q8 layout are the cost. Options, in
order: keep the folded two-per-thread register form and remove redundant sign
and permutation loads; test whether the fused transform-plus-product entry can
start the product's loads during the transform; then consider a warp-specialised
split.

Gate: the existing transform oracles (stored fp16 scale and exact integer sum
per block) must stay exact, and the parity suite must show identical logits.

### 4. GDN kernels

0.80 ms/token across conv, prep, scan and out. The scan is a recurrence, so it
is latency-bound rather than bandwidth-bound. Options: one persistent CTA per
head group with the state in registers across the layer, and fusing conv into
prep. Both change numerics-bearing code, so each needs the existing scan oracles
and a byte-identical parity check.

### 5. RMSNorm

0.37 ms/token over four launches per layer pair. The float4 kernel is close to
traffic-optimal for a 5 KB row; the remaining cost is launch count, so fold its
sum-reduction into the following projection's prologue only if the byte
accounting shows it saves traffic.

## The verify arm is the bigger opportunity

Measured on the real shapes with `DS4_PTQ1_BW_PROBE` (device weights, 100 calls):

| Shape | N=1 | N=4 | Loss |
|---|---:|---:|---:|
| ffn gate/up, 17408x5120 | 621 GB/s | 566 GB/s | 9 % |
| ffn down, 5120x17408 | 629 GB/s | **370 GB/s** | **41 %** |

That matches the arm timings: a verify pass costs 21 ms against 11.2 ms for a
single-row step, and the MTP-on arm needs 18-23 % while the off arm needs 12 %.

### Why the wide-row case collapses

`ds4_ptq1_pt_switch` picks `<4,4>` for a four-row pass. For K = 17408 the block
count is 136, so the shared-memory budget allows only four output rows per CTA.
A CTA then reads 4 x 17408 x 28/128 = 15.2 KB of weights but four tokens' worth
of activations, about 70 KB: activations outweigh weights 4.6 to 1. In the
single-row case the same CTA covers 16 rows, so weights dominate.

Raising `DS4_PTQ1_PT_SMEM_FLOATS` makes it worse, not better (8192 and 12288 both
regress to 308 and 341 GB/s), because the partials array grows with the row
count it is supposed to amortise.

### What the fix has to be (corrected after measurement)

The first answer here was "keep per-row partials in registers with one warp per
row". That was implemented and is slower on every shape (348 GB/s on gate/up N4
against 529), so rows per CTA is not the dominant cause. Chunked partials was
also tried: it lifts the starved case to 424 but drops the healthy one to 450.

What the three measurements agree on is register pressure inside the four-row,
four-token block dot: sixteen accumulators plus decode state per thread. Every
attempt to buy parallelism pays for it in occupancy.

Closing the gap needs a different kernel family - fewer live accumulators per
thread, or tensor-core arithmetic through the same packing - not another change
to this one.

## Measurement protocol

The decode-overhead stage lost a day to a bad comparison: the card idled at
210 MHz at session start, the first run of every arm read low, and the arm was
still ramping inside the measured window. Every gate in this stage uses:

1. one discarded warm-up run per session, then confirm `clocks.sm` is above
   1 800 MHz before recording;
2. arms interleaved per repetition (A, B, A, B, A), never blocked, so a thermal
   or clock drift hits both arms;
3. five repetitions per arm, report the median and the full list;
4. every claim from an untraced run; traces are for attribution, not speed.

A change is accepted only if its median beats the parent's with no overlap in
the per-repetition lists.

## Order and gating

1. Bandwidth accounting (item 1) - it decides whether item 2 is worth doing.
2. PTQ1_0 (item 2).
3. FWHT / Q8 (item 3).
4. GDN (item 4), then RMSNorm (item 5) if the accounting still justifies it.

Each item is its own patch and its own revert unit. Issue 59 closes only when
interleaved medians reach `100.39` tok/s MTP-off and `176.71` with three drafts,
or when a stage records why the roofline prevents it.
