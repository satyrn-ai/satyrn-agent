# Qwen4 backend-aware correctness acceptance design

## Intent

Replace the assumption that one llama.cpp Metal greedy trace is a unique
correctness oracle. Preserve the original exact 64-token failures as visible
evidence while making ds4 correctness acceptance depend on reproducible semantic
and numerical checks. The owner approved this approach on 2026-12-05.

## Evidence and rationale

The root-cause investigation is retained at
`evidence/qwen4-35b/parity/root-cause/ROOT-CAUSE.md` in the handoff evidence
tree. It shows:

- Prompt token IDs are identical in the compared chat cases.
- llama.cpp changes greedy tokens across CPU/Metal, batch partitioning, and
  graph observation/fusion paths.
- The primary-colors reference changes from `The` to ds4's `Here` when the
  llama.cpp eval callback forces layer tensors to be scheduler outputs.
- The Explain case first changes its MoE expert set at layer 28, where the
  reference rank-8/rank-9 router margin is about 0.002079 logit.
- The primary-colors case first changes its expert set at layer 24, where that
  margin is about 0.000351 logit.
- Earlier layer differences grow smoothly rather than identifying one isolated
  wrong layer.

Thus exact token equality against one llama.cpp Metal execution conflates
semantic correctness with execution-plan-specific floating-point and top-k
behavior.

## Goals

- Preserve every original exact-parity failure and its raw tokens.
- Require identical prompt IDs and validated chat/template behavior.
- Use independent numerical oracles and bounded full-logit comparisons.
- Diagnose MoE routing-boundary reversals instead of hiding them.
- Keep same-binary optimization checks bitwise exact where required.
- Retain ds4-eval and real tool-use integration checks.
- Make all reported reference backend, batching, and instrumentation settings
  explicit.

## Non-goals

- Do not mark the original exact 64-token gate as passed.
- Do not claim bitwise equality with llama.cpp CPU or Metal.
- Do not reproduce llama.cpp Metal fusion and scheduling in ds4.
- Do not weaken the requirement to investigate a new semantic or numerical
  regression.
- Do not implement external MTP as part of this acceptance change.

## Accepted approach

The correctness report has separate sections:

1. **Contract checks:** exact prompt IDs, tokenizer/chat fixtures, tensor
   shapes, finite values, and API behavior.
2. **Independent numerical checks:** independent double references and
   generic-bitwise comparisons for optimized kernels; full-model fixed
   autoregressive comparisons retain their predefined bitwise gates.
3. **Cross-engine numerical evidence:** full logits, top-k distributions,
   reference→ds4 KL, maximum absolute differences, and layer/router diagnostics
   where divergence occurs. Acceptance thresholds must be fixed before a new
   optimization measurement and must not be chosen to excuse a regression.
4. **Behavioral quality:** ds4-eval counts including incomplete cases, real chat
   and tool-use traces, and no parse/regrade errors.
5. **Legacy exact trace:** the original three 64-token comparisons remain
   listed as failed and unresolved as exact-match measurements, with the
   backend-instability root cause attached. They no longer constitute the sole
   definition of semantic correctness.

A new failure in contract checks, independent numerical checks, or behavioral
quality blocks promotion. A cross-engine argmax difference near a demonstrated
reference/backend or router tie is reported and investigated, not automatically
labeled either a pass or a ds4 semantic bug.

## Implementation and review

Update the main Qwen4 design and draft PR to reference this policy and the
root-cause report. Add a reusable comparison/report script when the existing
diagnostic tools are promoted from the evidence directory into the repository.
Any such script receives tests for token alignment, KL/max-difference
calculation, and explicit legacy-failure reporting. Keep the PR draft because
external MTP, broader quality coverage, and robust 2048 decode superiority
remain open.
