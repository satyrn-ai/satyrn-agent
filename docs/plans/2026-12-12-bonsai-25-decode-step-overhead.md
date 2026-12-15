# Bonsai 2.5 decode step overhead — plan

Spec: `docs/specs/2026-12-12-bonsai-25-decode-step-overhead-design.md`
Branch: `feat/bonsai-25-decode-parity` (PR 58)
Baseline head: `cc1115d`

## Goal

Remove the non-kernel decode time measured on 2026-12-12: 2.26 ms/token with
MTP off and 2.94 ms/token with three drafts. Close issue 59 when fresh
five-run medians reach `100.39` tok/s off and `176.71` tok/s with three drafts.

Not in scope: kernel arithmetic, the sticky launch-error change from the spec
(deferred), Metal, ROCm, distributed paths.

## Measured baseline

From `trace-off.0001.csv` and `trace-on.0001.csv`
(`.superpowers/sdd/2026-12-12-bonsai-25-fwht-q8/`):

| Item | MTP off | MTP on |
|---|---:|---:|
| Decode total, per token | 12.48 ms | 8.27 ms |
| Kernel time | 10.23 ms | 5.33 ms |
| Host gaps | 2.26 ms | 2.94 ms |
| Kernels in graphs | 35.8 % | 0 % |
| Kernels per token | 1 353 | 546 |

Captured today: 22 % of kernel time, one island per layer of the GDN path
(`conv`, `gdn_prep`, `gdn_scan`, `gdn_out`, part of the PTQ products and the
FWHT producer).

Eager today: 6055 PTQ1_0 product launches (138.9 ms of the 177.8 ms eager
total), 2967 float4 RMSNorm, 2944 `add_kernel`, 1472 `swiglu_kernel`, and the
attention group (`attn_prep`, `attention_group`, `attn_merge`).

## Task 1 — Capture the eager MLP tail

The attention-layer feed-forward suffix is position-independent: it reads the
post-attention activation, writes through PTQ products, `swiglu`, `add_kernel`,
and finishes with the layer-end norm. Today it runs eagerly on every layer.

1. Failing test first, in `tests/test_bonsai25_cuda.c`: a replay-versus-eager
   byte-equality fixture for the MLP tail at one and four rows, asserting the
   second call replays a graph (`ds4_gpu_decode_graph_begin` returns 1) and the
   output and guard bytes are identical to the eager encode.
2. Add the island and its key, following island 1's shape: refuse capture when
   any disqualifier is set, abort and retry eagerly on a refused encode, and
   keep replay byte-identical.
3. Gate: the test above, both memchecks, and a fresh trace showing the eager
   PTQ/`swiglu`/`add` share of the decode span falling.

Expected effect: most of the 6 055 eager PTQ launches per run move into graphs,
which is the largest single share of the 1.91 ms/token eager-launch cost.

### Task 1 investigation notes

Islands today: island 0 is gated on `DS4_N_HC == 4`, so Bonsai never takes it.
Island 1 is the attention-output-to-layer-end suffix and Bonsai only reaches it
on its GDN layers. The trace agrees: the captured set is `conv`, `gdn_prep`,
`gdn_scan`, `gdn_out`, the FWHT producer and 40 % of the PTQ products, while
attention layers run their prefix, attention group, and whole MLP eagerly.

The MLP tail's encode surface is already public:
`ds4_gpu_bonsai25_rms_norm_weight_rows_tensor`,
`ds4_gpu_bonsai25_ptq1_0_fwht_mm_tensor` (gate and up, then down),
`ds4_gpu_swiglu_tensor`, and `ds4_gpu_add_tensor` for the residual. No new
kernel is needed; the work is the island key, the dispatcher wiring, and the
refusal conditions.

Open question for the test: the existing fixtures drive the decode-graph state
machine with their own encode function, so a fixture alone would pass without
any production change. The failing test must therefore be dispatcher-level: run
a second identical decode step and assert the MLP-tail island replayed. Pick the
observation point (a replay counter or the existing graph support/state entry)
before writing the test, so the test cannot pass on a fixture-only change.

### Task 1 test seam (superseded by the correction below)

`ds4_cuda.cu` already counts `g_decode_graph_captures` and
`g_decode_graph_replays`, but nothing exposes them, and the island logic lives
inline in the `ds4.c` dispatcher where a test cannot reach it.

Decision: implement the MLP tail's capture/replay as one production entry in the
CUDA layer (a Bonsai-named function that owns its island key), and let the
dispatcher call it. The test calls the same entry twice with the same weights
and buffers, then asserts:

1. the first call runs eagerly and writes the expected bytes,
2. the second call replays (counters show one capture and one replay),
3. replay output and guard bytes equal an eager encode from the same inputs,
4. a changed weight range or a refused shape falls back to eager instead of
   replaying a stale graph.

That test fails today because the entry does not exist, and it cannot pass on a
fixture-only change. The counters stay internal; the test reads them through the
new entry's return value, not through a new test-only API.

### Task 1 test seam (corrected)

The entry above cannot exist in the CUDA layer. The production MLP tail is
dispatcher code, in `qwen35_graph_forward_tokens`:

```c
rms_norm_weight_rows(mixed, R, l->ffn_norm)
qwen4_graph_gemv(ffn_gate, l->ffn_gate, mixed)
qwen4_graph_gemv(ffn_up,   l->ffn_up,   mixed)
swiglu(ffn_mid, ffn_gate, ffn_up, T * F)
qwen4_graph_gemv(blk,      l->ffn_down, ffn_mid)
add(R, R, blk, T * E)
```

Both `rms_norm_weight_rows` and `qwen4_graph_gemv` already dispatch to the
Bonsai entries, so the island wraps this sequence rather than replacing it.

Corrected seam: extract this sequence into one dispatcher function that owns its
island key, mirroring `island_b_ok`, and call it from the layer loop. The test
must then be model-backed, in `tests/test_bonsai25_live.c`:

1. run one decode with graphs enabled and one with graphs disabled, and assert
   identical tokens and identical logits bytes;
2. assert the decode-graph replay count per token is at least the trunk layer
   count, which only holds once every layer's MLP tail replays. Today it is
   about 48 per token (GDN layers only) against a 64-layer trunk.

Observation needs one public session accessor for the replay counter, beside the
existing `ds4_gpu_decode_graphs_supported`. That is engine observability, not a
test-only seam.

## Task 2 — Capture the eager prefix up to attention

Norms and QKV projections before attention are position-independent, but the
rope and KV-store steps read `pos` from a host argument, which is why the prefix
is excluded today.

1. Move the decode-time position into a device buffer refreshed once per
   forward, and have the rope and KV-store call sites read it. Host argument
   stays for the API; only the decode path changes.
2. Failing test first: replay-versus-eager equality for the prefix at `pos`
   values that differ between capture and replay, proving the captured graph
   reads the refreshed position rather than the captured one.
3. Add the prefix island.
4. Gate: the position-refresh test, a parity run at two different prompt
   lengths, and the same trace and median gates as Task 1.

## Task 3 — Capture verify mode

Verify decode runs with no graph coverage: `0081` refuses decode graphs under
verify modes because the graph key would need the draft tokens.

1. Move the per-pass draft tokens into a device buffer and refresh it before
   replay, so the key becomes draft-independent.
2. Failing test first: a verify fixture that captures with one draft set,
   replays with a different draft set, and asserts the accepted rows, tokens,
   and counters match the eager path exactly.
3. Lift the `0081` refusal for the decode path only, keeping it for every other
   verify caller, and record why in the patch provenance.
4. Gate: the draft-refresh test, the model-backed MTP suite, and the live
   five-prompt parity run with counters `102/37/139/4/0` unchanged.

## Task 4 — Select on device

`ds4_session_builtin_mtp_verify_select` copies one `DS4_N_VOCAB` row per verify
row into `s->logits`, then the caller scans it on the host. Every forward
therefore starts after a 0.93 ms host stall.

1. Failing test first: a fixture that compares the new single-readback selection
   against the existing per-row path over randomised logits, including ties,
   zero accepted rows, and a fully accepted pass.
2. Add a selection kernel that walks the verify rows, compares each argmax with
   the draft token, and writes the accepted count, the next anchor, and the
   emitted tokens into one small device buffer.
3. Read that buffer back once per pass, after the pass's last kernel. Keep the
   public call sequence; the harness keeps calling select per row, backed by the
   buffered result, so no caller contract changes.
4. Gate: the selection fixture, exact tokens on all five prompts, and the
   counters unchanged.

Order: Task 1, Task 2, Task 3, Task 4. Each task is its own commit series and
its own patch export; a failed gate reverts that task alone.

## Verification per task

```bash
tools/ds4-cuda.sh make -C .ds4/tree CUDA_ARCH=sm_86 test-bonsai25-cuda
tools/ds4-cuda.sh make -C .ds4/tree CUDA_ARCH=sm_86 test-qwen4-cuda
uv run --frozen prek run --all-files --show-diff-on-failure
bash tests/ds4_tools_test.sh
uv run --frozen pytest tests/e2e/model_free --cov=satyrn_agent --cov-branch \
  --cov-report=term-missing --cov-fail-under=100
```

Live benchmark, at the end of each task, with the GPU held exclusively:

```bash
BONSAI25_MODEL=.../Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf \
BONSAI25_REFERENCE=$PWD/tests/e2e/bonsai25/reference.json \
  ./tests/test_bonsai25_live            # five prompts, one warmup, five runs
```

A decode trace before and after each task, using
`.superpowers/sdd/2026-12-12-bonsai-25-fwht-q8/trace-run.sh` and
`trace-group.py`, recording the captured share and the gap totals.

## Risks

- Capture memory grows with island count. Record it and cap it.
- Verify capture failed once before; the draft-refresh test is the guard.
- The 0.93 ms stall split is inferred from gap placement. Task 4 starts with a
  host-timer measurement in the harness to confirm the split before the kernel
  is written. If the stall is not selection, stop and re-plan Task 4.

## Task 2 implementation note

`qwen35_graph_attention` has exactly one call site (the trunk loop), so its
position-free prefix splits cleanly: the attention norm plus the q/k/v
projections, with `ds4_gpu_qwen35_attn_prep_tensor` as the first
position-dependent call. That prefix becomes island 3 and needs no device
position buffer; only the attention block after it does.

`CUDA_DECODE_GRAPH_ISLANDS` is 3 today (indices 0-2), so it grows to 4. The
entry table stays small: 64 layers x 4 islands x 4 variants.

The counter gate from Task 1 cannot be reused as-is. Island 1 replays on only 42
of 64 layers, so a total of `2 x trunk` would be exactly at the boundary and
would fail on a legitimate configuration. The gate for island 3 therefore needs
per-island counts: extend the CUDA accessor with a per-island replay count, have
the session accessor report how many trunk layers take the gated-attention path
(`!ds4_qwen4_layer_is_linear`), and require one island-3 replay per such layer
per generated token. That fails today at zero and cannot pass on a partial
change.

## Task 4 re-plan (measurement falsified the premise)

The plan's stop condition fired. Timing the four built-in MTP phases in the live
harness over three ordinary-prompt runs gives, per 24 tokens:

| Phase | ms per run | ms per token |
|---|---:|---:|
| draft | 46.0 | 1.9 |
| verify | 124.9 | 5.2 |
| select | 3.5 | 0.15 |
| commit | 11.4 | 0.47 |

Selection is 0.15 ms/token, not the 1.36 ms/token the spec attributed to it. An
on-device selection kernel would therefore be worth under 1 % of the on-mode
budget and does not justify a new engine API and kernel.

The spec's 0.93 ms per-forward stall is real but sits inside `verify`, which
bundles the forward with its host staging and its `T`-row logits readback
(2.4 MB per four-row pass). The next step is to split `verify` into forward,
staging and readback before choosing a task 4, because the plausible target has
changed from selection to readback volume and per-pass host staging.

Do not implement on-device selection until that split is measured.

### Task 4 re-plan: measured split

Three ordinary-prompt runs, MTP on, 24 tokens each, with the new verify-phase
timers (`0091` plus the forward/readback split):

| Phase | ms/token |
|---|---:|
| verify forward (includes in-forward launch gaps) | 4.97 |
| draft | 1.95 |
| commit | 0.47 |
| verify readback (4 rows, 2.4 MB per pass) | 0.33 |
| select | 0.15 |

The sum is 7.87 ms/token, which matches the traced 8.27 ms/token within run
variance. Two conclusions:

1. On-device selection would save 0.15 ms/token at most. Dead.
2. The largest remaining host item inside a verify is the in-forward launch gap,
   about 1.6 ms/token, which only more capture removes. The verify attention
   block is the last uncaptured region, and island 1 is the island that would
   need a draft-independent key.

Recommended order for the rest of the stage: verify attention capture first,
then readback trimming (only the accepted prefix's rows leave the device, worth
about 0.2 ms/token), then commit cost. On-device selection stays dropped unless
the other three change the balance.

## Verify attention capture: scope check

Island 1 never covered Bonsai's attention block. It is gated on
`fuse_attn_out_hc`, which is the DS4.1 hyper-connection fusion, so on Bonsai it
only ever captured the GDN layers' tails (42 of 64 layers replay it).

The attention block splits as:

```c
attn_prep(... pos0 ...)          /* rope + KV store: position-dependent */
attention_{fa,short,decode}(... pos0 ...)
gemv(blk, attn_output, attn_o)   /* position-free */
```

Only the last line is position-free. It is one launch per gated-attention layer,
16 per token, about 0.02 ms/token. Capturing it alone would add an island for
noise-level gain.

Everything worth capturing needs `pos0` off the host argument. That position is
already on the device as `pos3` for the row tables, but `attn_prep` and the
attention kernels take it as a host scalar, and those entry points are shared
with the Metal path. The work is therefore:

1. add a device position scalar, written once per forward;
2. let `attn_prep` and the attention kernels read the position from it, keeping
   the host argument for callers that still pass one;
3. capture islands 4 (attn_prep + attention) keyed by row count, as islands 2
   and 3 now are;
4. prove parity with a replay-versus-eager fixture where the captured position
   differs from the replayed one - that is the test that a stale capture would
   fail.

Step 2 changes a shared entry point, so it needs a Metal-path review, not only
CUDA tests.

## Kernel-time stage: measured starting point

Attribution from the fresh trace at `9f118f4a` (24 tokens, MTP off), joined with
the launch-site byte accounting:

| Item | ms/token | Bandwidth |
|---|---:|---:|
| PTQ1_0 product | 7.50 | 717 GB/s (77 % of peak) |
| everything else | 2.65 | 300 GB/s on 0.79 GB |
| launch gaps, graphs off | 1.73 | - |
| total | 11.88 | 528 GB/s |

Corrected after `0097`: PTQ1_0 blocks are 28 bytes, not 24, so every byte figure
below was 14 % low. The product is at 77 % of peak, not 66 %, and the remaining
headroom on it is under 1 ms.

The product is not at 40 % of peak: measured against the bytes it actually
reads it is at 66 %. The earlier 40 % figure divided the whole decode time into
product bytes.

Target arithmetic, gaps at the 1.25 ms measured with graphs on:

- `100.39` tok/s is 9.961 ms/token;
- if the other families stay at 2.65 ms, the product must reach 760 GB/s
  (81 % of peak) - possible but tight;
- splitting the work - product to about 700 GB/s and the other families to
  about 2.0 ms - lands at 9.7 ms.

So the stage needs both, and the other families matter as much as the product.

### Next experiments, in order

1. Product: raise memory-level parallelism per thread by loading two 24-byte
   items per iteration, with the same accumulate order so parity is exact.
   `DS4_PTQ1_PT_THREADS` and `DS4_PTQ1_PT_MAX_ROWS` were both swept and neither
   changed anything (388 GB/s either way, parity clean), so occupancy and thread
   count are not the limit; in-flight bytes per thread may be.
2. Other families: the 430-launch transform producer at 2.6 us each is 1.14
   ms/token on its own, so it is latency, not traffic - capture it rather than
   tune it.
3. GDN, RMSNorm and attention only after the first two, since together they are
   0.61, 0.36 and 0.23 ms.

## Kernel-time stage: knobs exhausted on the product

Swept on the real decode shapes with the hash cache in place (12 s per run),
graphs off, parity checked each time:

| Knob | Values | Result |
|---|---|---|
| `DS4_PTQ1_PT_MAX_ROWS` | 4, 16 | 388 vs 388 GB/s, no change |
| `DS4_PTQ1_PT_THREADS` | 128, 256 | 388 vs 388 GB/s, no change |
| `DS4_PTQ1_PT_SMEM_FLOATS` | 2048, 4096, 8192 | 293.6, ~285, 301.0 ms - 4096 is the tuned point |
| two items in flight per thread | on, off | 292.9 vs 285 ms, no gain |

So neither occupancy, nor thread count, nor per-thread memory-level parallelism
is the limiter. The product reads 4.61 GB/token at 615 GB/s, which is 66 % of the
card's peak, and the remaining gap needs a different kernel structure rather than
a parameter change.

## Blocker for the next attempt

An isolated microbenchmark (`DS4_PTQ1_BW_PROBE` in
`tests/test_cuda_q8_0_gemv.cu`) is the right tool for iterating on kernel
structure without a 12 s model run, but the version that copies weights into
device memory crashed and left core files; the host-pointer version measured
235 GB/s, which is not the production path. Fix the probe first: allocate the
weights the way `cuda_resolve_weight_ptr` does, verify one call against the
host-pointer path, and only then try structural changes (vectorised 24-byte
block load into registers, streaming `__ldcs` hints, or a warp-per-two-rows
layout).

## Where the remaining 1.4 ms is

With graphs on the decode is 11.4 ms: 7.50 product, 2.65 other kernels, 1.25
gaps. Reaching 9.961 ms needs the product near 800 GB/s (1.7 ms) or a
combination of product gains and completing capture coverage (attention block,
residual adds, ~0.4 ms). Parameter sweeps are done; both remaining paths are
structural.

## Where the target now stands

Measured with the hash cache and one warm-up run discarded:

| Arm | decode | tok/s | target | share |
|---|---:|---:|---:|---:|
| MTP off | 269.4 ms | 89.1 | 100.39 | 89 % |
| MTP on, 3 drafts | 166.9 ms | 143.8 | 176.71 | 81 % |

Both need work: 12 % off-mode, 23 % with drafts.

### Why the product cannot close it alone

At 717 GB/s the product is 77 % of the card's peak, and the layout caps it
below 100 %. `block_ptq1_0` is 28 bytes, so a warp reading 32 consecutive blocks
touches 8 sectors for 896 bytes of data: 1024 fetched, 87.5 % useful. That puts
the practical ceiling at about 819 GB/s, so under 1 ms is available there.

Padding rows to 128-byte boundaries would need the row stride to be a multiple
of 32 blocks - 64 blocks instead of 40 for a 5120-wide row, which costs 60 % more
memory. That is not a trade worth making.

### What is left, by size

1. **Launch gaps, 1.25 ms.** The attention block (prep, group, merge: 46 launches
   per token) and the attention output projection are the last uncaptured
   regions. Capturing them needs the position off the host argument, which is
   the CUDA-side device-position work already scoped in the spec.
2. **Other kernels, 2.65 ms.** The transform producer is 430 launches at 2.6 us
   each: latency, not traffic, so capture helps it more than tuning would.
3. **Product, under 1 ms.** Sector alignment ceiling above.

Add folding into island 2 was re-tested under the clean protocol - 277.0 vs
273.6 ms medians, overlapping lists - so the earlier rejection stands.
