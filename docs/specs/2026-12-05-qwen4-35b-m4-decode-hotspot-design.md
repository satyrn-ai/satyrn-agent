# Qwen4-35B M4 Decode Profiling and Hotspot Optimization Design

Date: 2026-12-05
Branch: `feat/qwen4-35b-ds4`

## Intent and why

Continue the stock Qwen4-35B-A3B Q4_K_M optimization toward llama.cpp decode
parity on Apple M4 Max. The current default is about 46 t/s versus llama.cpp's
67 t/s. Existing timing shows about 20.3 ms in GPU execution and 0.35 ms in
host encoding, so the next change must be selected from GPU time evidence,
not from the size of a weight or a convenient fusion alone.

## Goals

- Add opt-in decode-stage diagnostics that attribute GPU time to PLE,
  hyper-connection attention, GDN, full attention, hyper-connection FFN, MoE,
  and the output head.
- Select one measured hotspot and implement its smallest credible Metal
  optimization with test-first numerical oracles.
- Compare the old and new paths in one binary at 2048 and 8192 context tokens,
  using at least three fresh processes per arm and 128 generated tokens.
- Promote a new default only when the measured improvement is robust. Keep a
  slower or mixed result opt-in or exclude it, as the combine-norm experiment
  did.
- Publish the measurements, numerical evidence, and remaining gap in draft PR
  #50 without weakening the unresolved exact-parity disclosure.

## Non-goals and anti-goals

- No external Qwen4 MTP, DFlash substitution, stock-GGUF modification,
  repacking, quantization change, or download.
- No prefill-dispatch, CUDA/ROCm, NAX/raw16, vision, multi-GPU, or unrelated
  model changes.
- Do not claim that synchronized diagnostic timings reproduce production
  throughput; they attribute time but add synchronization overhead.
- Do not stack several kernel changes before identifying which one helped.
- Do not trade away exactness, output guards, alias rules, or existing backend
  behavior for speed.
- A benchmark win does not resolve the failed exact 64-token llama.cpp chat
  parity gate and does not make the PR ready.

## Constraints

- Work only in the existing clean worktree
  `.worktrees/qwen4-35b-ds4` on `feat/qwen4-35b-ds4`.
- Keep ds4 pinned at `5379c1c9ac315f1540371b06a3db88491d4059ff`; export scratch
  engine commits with `ds4-export` and reconstruct with
  `ds4-check --model qwen35`.
- Use `devenv` + `uv`, one model process at a time, `timeout -k 10` for model
  runs, and `lsof | grep -E '\.gguf|libds4'` before every build/model run.
- Use the unmodified
  `/Users/koudai/models/Qwen4-35B-A3B-Q4_K_M.gguf`; llama.cpp remains pinned
  and reference-only at `59b716523f1ba73be12a9f0f51eb4c072b7fa523`.
- New runtime behavior starts with a focused failing test. Preserve the
  failing and passing logs.
- Repository docs, evidence, commits, benchmark summaries, and PR text are
  English. Chat responses are Japanese.

## Approaches

1. **Q6_K output-head optimization only.** The 248320 by 2048 Q6_K matrix is
   about 398 MiB and is easy to isolate, but its share of the 20.3 ms GPU time
   is not yet known. Rejected as the first blind change.
2. **Routed-MoE decode kernels first.** Forty layers and their Q6_K/Q4_K row
   kernels offer a potentially larger payoff, but this is a broad and costly
   place to start without timing. Rejected as the first blind change.
3. **Profile-guided single-hotspot optimization (selected).** Use the existing
   timestamped Metal encoder diagnostic, choose the largest credible hotspot,
   and change one kernel at a time. This avoids new synchronization and
   prevents repeating the numerically correct but slower combine-norm
   experiment on an unmeasured target.

## Decode diagnostics

Use the existing `DS4_METAL_ENCODER_TIMELINE=<path>` diagnostic. It samples
Metal timestamps at compute/blit encoder boundaries and records kernel name,
grid, threadgroup shape, dispatch count, caller address, and duration without
adding 162 blocking waits per token. Do not extend `DS4_QWEN4_TIMING=2` to
single-token forwards: its `ds4_gpu_end_commands()` boundaries would charge
synchronization fixed costs 40 times to per-layer groups but only once to the
output head, biasing the ranking.

Run one unmodified default-binary process at each of 2048 and 8192 context
tokens. Discard prefill/warmup, collect at least 50 ordinary decode steps, and
aggregate encoder durations into `ple`, `hc_attn`, `gdn`, `attn`, `hc_ffn`,
`moe`, and `output_head` by kernel name, grid, and the validated positional
record template of each trunk layer. The default `flush_layer=2` produces two
command buffers per decode token: sum both buffers into one step before taking
medians. Batch A contains PLE and no output head; batch B contains exactly one
output head. Keep inter-encoder and head/tail gaps and unattributed records
separate rather than charging them to a model stage. The existing MoE kernel
names provide routing, gate/up, down, and reduce detail, so
`DS4_QWEN4_MOE_PROFILE` remains prefill-only.

The output head is identified by its final dense Q6_K dispatch and stock
248320-row grid (`62080x1x1`), not by kernel name alone. Position, not a shared
kernel/grid key, distinguishes PLE from full-attention Q and the first HC-mix
triple (`hc_attn`) from the second (`hc_ffn`). Validate the timeline before
using it: attributed durations plus head, inter-encoder, and tail margins must
reconcile with each command buffer's GPU span within 10%, and unknown records
must account for less than 5% of its GPU span. Otherwise stop and fix the
mapping instead of ranking hotspots. Percentages use the median sum of the
seven attributed groups per decode step, not an instrumented wall-clock total
and not the old 20.3 ms estimate.

This requires no production-path change. Any analysis helper is evidence-side
or test tooling, is deterministic, and retains the raw timeline. Normal runs
and all existing timing modes remain unchanged.

## Hotspot selection

Profile both 2048 and 8192 before selecting a target, using at least 50 decode
steps (two command buffers each) per context. The 2048 profile is the primary hotspot selector;
8192 is the context-sensitivity check and later performance guardrail. If the
largest groups differ, select the largest 2048 group that also accounts for at
least 10% at 8192. If no group satisfies that rule, stop and split the work
into separate context-specific designs rather than hiding the disagreement.

Prefer a primary group accounting for at least 15% of the seven-group GPU-time
sum. If no group reaches 15%, select the largest one and record why a small,
bounded experiment is still justified. A candidate must also have a concrete,
bounded implementation difference from the pinned llama.cpp path.

Before editing the selected kernel, add a short implementation addendum to
this document naming the exact function, current algorithm, reference
algorithm, dispatch predicate, numerical oracle, and rollback switch. This is
a builder-level technical choice within the approved profile-guided approach;
it does not expand the non-goals.

## Numerical and performance acceptance

- Start with an independent exact test at the selected kernel's stock shape,
  including ragged/tail cases where applicable, output guards, aliases, and
  enable/override behavior. Watch it fail before implementation.
- Compare ordinary decode logits at the same autoregressive position. Require
  the same argmax and, unless the addendum proves bitwise equality, reference
  to candidate KL no greater than `0.0000416593` and maximum absolute logit
  difference no greater than `0.607279`. Stop on a larger change and isolate
  its cause.
- Keep the previous implementation selectable in the same binary with a
  narrowly named environment switch for A/B. Default dispatch remains the old
  path during measurement.
- Run seven interleaved fresh-process pairs per context, alternating old/new
  order with an ABBA schedule to limit thermal and background drift. Each arm
  uses the same binary, identical prompt files, and 128 decode tokens. Record
  every run, pair, median, environment, commit, and command. Do not modify the
  repo-wide speed-bench harness or relax its bit-identity requirement; use a
  task-local benchmark parser for the environment-controlled ds4-bench arms.
- `gen_steady_tps` is the authoritative throughput column; `gen_tps` is
  secondary. Promote the new path by default only if both context medians
  improve by at least 5%, at least 6 of 7 interleaved pairs improve at each
  context, and the numerical gates pass. A smaller, slower, or mixed result
  stays opt-in or is removed.
- Any promoted default is limited to Apple M4 Max, the measured device. Other
  Metal devices and backends retain their old dispatch unless the user
  explicitly sets the new override. Test that device scoping and the explicit
  off/on overrides.
- Compare the final default with the pinned llama.cpp result. Do not infer
  parity from one context or one process.

## Verification and delivery

Run the selected kernel test, reconstructed Qwen model/host/n-gram/kernel and
frontend/session-state suites, the full static gate, the portable shell suite,
and model-free Python with 100% coverage. Refresh `ds4-eval` hard-smoke if the
selected change can affect generated tokens, and disclose passed, failed, and
incomplete counts.

Export a new sequential patch with all required trailers, update the patch
ledger, commit locally, and push the already-authorized branch. Update draft PR
#50 and rerun its review loop after the push. Record all findings and their
dispositions. Do not merge or mark ready. Leave no GGUF or `libds4` holders.
