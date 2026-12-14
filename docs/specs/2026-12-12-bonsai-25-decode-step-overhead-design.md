# Bonsai 2.5 decode step overhead — design

**Status:** proposed. Issue 59 remains open until fresh full-corpus decode medians
reach `100.39 tok/s` with MTP off and `176.71 tok/s` with three drafts.

## 1. Context

The Bonsai 2.5 decode path has had six kernel-level stages: Q4_0 MMVQ, register
warp FWHT/Q8, specialized FWHT loads, float4 RMSNorm, split-key attention, and
the eight-lane verify GDN scan. Kernel work is now close to the pinned PrismML
reference: PTQ1_0 products are faster, RMSNorm and attention are at or ahead,
and Q4_0 and FWHT/Q8 have closed most of their gap.

The end-to-end targets are still unmet, and the residual is no longer in the
measured kernel families. A fresh decode-window CUPTI trace on the exported
head (`d9cf042`) shows that 18 % of the MTP-off decode span and 35.5 % of the
three-draft span is *not kernel time*.

## 2. Measured evidence

One prompt (`ordinary`), 24 generated tokens, RTX 3090, PTQ1_0, parity passing
in both arms. Traces and logs are in
`.superpowers/sdd/2026-12-12-bonsai-25-fwht-q8/`.

| View | MTP off | MTP on, three drafts |
|---|---:|---:|
| Decode span | 299.626 ms | 198.594 ms |
| Kernel time | 245.612 ms | 127.995 ms |
| Host gaps | 54.014 ms (18.0 %) | 70.599 ms (35.5 %) |
| Kernels launched | 32 476 | 13 106 |
| Kernels inside a CUDA graph | 35.8 % | **0 %** |
| Gaps between launches | 29 115 | 13 105 |

Per generated token:

| Item | MTP off | MTP on |
|---|---:|---:|
| Total decode | 12.48 ms | 8.27 ms |
| Kernel time | 10.23 ms | 5.33 ms |
| Gap before the per-forward `transform_block` | 0.35 ms | 1.36 ms |
| All other gaps | 1.91 ms | 1.59 ms |
| Gap total | **2.26 ms** | **2.94 ms** |
| Remaining gap to target | 1.995 ms | 0.603 ms |

Kernel families, per token, MTP off: PTQ1_0 products 7.52 ms, FWHT/Q8 1.00 ms,
GDN/convolution 0.80 ms, RMSNorm 0.37 ms, other 0.32 ms, attention 0.22 ms.

Two facts drive this design:

1. **MTP-off decode is launch-bound.** 1 213 gaps per token at a 1.25 µs median,
   totalling 1.91 ms per token. That alone exceeds the entire 1.995 ms gap to
   target, before any kernel improvement.
2. **MTP-on decode pays a per-forward host stall.** Every forward is preceded by
   a 0.93 ms host stall, and the three-draft loop runs about 1.5 forwards per
   token, so the stalls cost 1.36 ms per token. Verify-mode decode runs with no
   graph coverage at all, by design (`0044` refuses decode graphs under verify
   modes).

Kernel work already reaches the target on its own in the on-mode arm: 5.33 ms
of kernel time against a 5.659 ms target.

**Caveat.** These are single cold traced runs, and the tracer inflates both
kernel and gap times. MTP-off decoded at 12.48 ms/token here versus an 11.956 ms
median; MTP-on at 8.27 versus a 6.262 ms median. The *shares* and the location
of the stalls are the reliable signal, not the absolute times.

## 3. Problem

Decode time is dominated by work that is not arithmetic: kernel launches, host
argument setup, per-forward readback stalls, and a total absence of graph
coverage in verify mode. PrismML's decode pays a similar kernel cost but does
not pay this overhead per token.

## 4. Goals

1. Remove at least 1.5 ms/token of MTP-off decode overhead.
2. Remove at least 1.2 ms/token of three-draft decode overhead.
3. Hold exact tokens, existing log-probability bounds, and the MTP counters
   (`drafts_offered/verify_calls/verify_rows/max_rows/serial_calls`).
4. Keep every strict standalone kernel gate from the earlier stages green.

## 5. Non-goals

- No change to kernel arithmetic, numerics, packing, or tolerances.
- No new kernel-level optimization stage. FWHT/Q8 and GDN are already measured
  and are not re-opened here.
- No Metal, ROCm, or distributed-path change. Decode-island capture stays
  CUDA-only, as it already is.

## 6. Design

Two independent work items, sequenced by measured size.

### A. Launch count and per-launch cost (largest item)

**A1. Cover the remaining eager launches in MTP-off decode.** 64 % of the
32 476 launches are eager. Extend decode-island capture so each layer's eager
middle is captured as well, keeping the existing position-independent island
contract, or add the missing island for the section between the current two.
Success is measured by the recorded `graph_node` share and by the gap total.

**A2. Extend capture to verify mode, or batch its launches.** `0044` refuses
decode graphs under verify modes because the verify graph key includes the
draft-token arguments. Two acceptable resolutions: move the draft tokens into
device memory so the graph key becomes position- and draft-independent, or
reduce the launch count by fusing the per-row verify sequence. The first is
preferred because it removes all 546 launches per token; the second is a
fallback if capture proves numerically unsafe.

**A3. Remove per-launch host calls from the hot path.** Almost every CUDA launch in
the decode path is followed by a `cudaGetLastError()` check through `cuda_ok`
(387 sites in `ds4_cuda.cu`, one per launch in the MMQ and Bonsai files). Route
that check through a sticky debug mode so the hot path issues one error check per
forward instead of one per kernel. This is a small, mechanical win and must not
hide a real launch failure: the sticky check still reports the first error.

### B. Per-forward host stall (second item)

Every forward waits about 0.93 ms (on) or 0.38 ms (off) on the host before its
first kernel. The work is logits readback and MTP selection:

- `ds4_session_builtin_mtp_verify_select` copies one full vocabulary row
  (`DS4_N_VOCAB` floats) into `s->logits` for every verify row, and the caller
  then scans that row on the host.
- The harness runs one host argmax per row and per token.

> Measured and re-planned 2026-12-12: the live harness timed the four
> phases and selection is 0.15 ms/token, against 5.2 for verify and
> 1.9 for draft. Do not build the on-device selection described below
> until verify is split into forward, staging and readback. See the
> plan’s "Task 4 re-plan" section.

Replace the per-row readback plus host scan with one on-device selection: a
kernel picks the accepted prefix across the verify rows and writes the accepted
count, the next anchor token, and the emitted tokens into a small device buffer.
The host reads back that buffer once per pass, after the pass's last kernel,
instead of once per row.

The harness keeps its public call sequence; only the transport underneath
changes. A parity run must prove the selected tokens and accepted counts are
identical to the per-row path.

## 7. Sequencing and decision rules

1. Ship A3 first: it is small, mechanical, and measurable on its own.
2. Ship A1 next: MTP-off is the weaker mode (83.3 % of target) and its gap is
   almost entirely launch overhead.
3. Ship A2 after A1: same mechanism, harder correctness argument.
4. Ship B last: it dominates the on-mode residual, but the on-mode target is
   already within reach once A2 lands.

Stop a work item and revert it if its own gate fails. Do not carry a partial
capture, and do not relax a parity bound to make a capture pass.

## 8. Gates

Each item, on the exported head:

1. Host and CUDA suites pass, including ordinary, verify, and model-backed MTP
   memchecks with zero errors.
2. A fresh five-run live benchmark per mode on the five-prompt corpus:
   no token mismatch, log-probability bounds held, and MTP counters unchanged.
3. Recorded decode medians improve over `83.641` tok/s off and `159.681` tok/s
   with three drafts.
4. A fresh decode trace records the `graph_node` share and the gap totals
   against this document's table.
5. Patch export and pristine reconstruction pass.

Issue 59 closes only when fresh five-run medians reach `100.39` and
`176.71` tok/s. Record the remaining gap and the timing variance even when an
item passes.

## 9. Risks

- **Capture correctness.** A replay must be byte-identical to the eager encode.
  The existing abort-and-retry path stays; a refused capture falls back to eager.
- **Graph memory.** More islands mean more graph memory per layer. Record the
  added footprint; refuse capture above a fixed budget rather than failing late.
- **Attribution risk.** The 0.93 ms on-mode stall is inferred from gap placement,
  not from host instrumentation. Task 1 of the plan must add host timers around
  draft, verify, select, and commit to confirm the split before B is implemented.
- **Tracer overhead.** All numbers here come from one traced run per mode. Any
  claim of improvement must come from untraced medians.

## 10. Evidence

- Traces: `.superpowers/sdd/2026-12-12-bonsai-25-fwht-q8/trace-{off,on}.0001.csv`
- Logs: `trace-{off,on}.log`
- Grouping tool: `trace-group.py` in the same directory
- Baseline comparison: `docs/reports/bonsai-2-5-27b-validation.md`
