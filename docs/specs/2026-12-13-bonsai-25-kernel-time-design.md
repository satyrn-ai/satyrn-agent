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

## Correction: the roofline premise was wrong

The first measurement from the byte accounting in `0056` and `0057` shows decode
reads **0.81 GB per token**, not the 6.23 GB of the model file: Bonsai 2.5 routes
experts, so only the selected ones are read. At 11.5 ms/token that is about
**70 GB/s, seven percent of the 3090's 936 GB/s**.

Everything derived from "one full weight read per token" is therefore void:

- the 6.66 ms/token floor and the 150 tok/s ceiling do not apply;
- "the product runs at 829 GB/s, 88 % of peak" was file size divided by product
  time, and is wrong by an order of magnitude;
- there is no bandwidth wall at the target. `100.39` tok/s is 9.961 ms/token, and
  even 9.961 ms would only be 81 GB/s of traffic.

The budget is latency, occupancy and instruction throughput on small routed
matvecs, not bandwidth. A kernel that reached 400 GB/s at 0.81 GB/token would
decode in 2.0 ms/token.

### What that changes in the work items

Item 2 no longer asks the product to close a bandwidth gap. It asks why a 0.81 GB
token takes 11.5 ms. In order: per-projection grid geometry against the SM count
for the routed shapes, whether the 24-byte trit block load coalesces across a
warp, whether the expert loop serialises, and dependent-load latency inside one
warp. Item 1 stays as written - the accounting is what produced this correction
and must stay accurate per family.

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
