# Bonsai 2 9B on Metal Validation Report

Status: implementation in progress. No live model evidence is claimed yet.

## Baseline

| Item | Value |
| --- | --- |
| Base stack | PR #90 head `008e242dfa4bc26385ce4ef495d5924d1e582f35` (contains #51 and #52) |
| Upstream ds4 pin | `f9d70f7b2b962523c4d93624d1ff1651153031df` |
| qwen35 patch count | 112 |
| Python | 3.14.10 |
| Compiler | Apple clang 21.0.0 (clang-2100.5.3.3) |
| Host | macOS 27.3, Apple M5 Max |

## Target artifact and reference facts

- Repository: `prism-ml/Ternary-Bonsai-2-9B-gguf` at revision
  `82265ccc78ddaac4700286a35e9badcc32376dd9`.
- Supported artifact: `Ternary-Bonsai-2-9B-PQ2_0.gguf`, 2,416,851,840 bytes,
  SHA-256 `7a89ab48f5038c704480f60781f9b8d4035351f5f6beb7d11fad80001fde23f9`.
- Architecture: `qwen35`, 32 blocks, hidden 4096, FFN 12288, 16/4 heads,
  GDN rank 32, group count 16, state size 128, inner size 4096, conv kernel 4,
  full-attention interval 4, rope dim count 64 with sections `[11, 11, 10, 0]`,
  context 262144, vocab 248320.
- Tensor inventory: 427 tensors of F32 and PQ2_0 only; no MTP/nextn block.
- Bonsai profile: block 4096, sign widths `[4096, 12288]`, 16,384 sign values,
  sign digest `b184319e261905c9eec44b34a74aabfeaf52d0e078ff41bed83b061a34fb18fd`,
  201 forward weight names, inverse `token_embd.weight`, `gdn_v_grouped = true`,
  untied `output.weight`.
- Chat template SHA-256:
  `a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715`;
  exposes `enable_thinking`, no `reasoning_effort`.
- Sampling: thinking 1.0/0.95/20/0.0 plus presence penalty 1.0; non-thinking
  0.7/0.80/20/0.0 plus presence penalty 1.5; repetition penalty off; penalty
  window 64.

## Task 3 host profile

- Added `DS4_VARIANT_BONSAI2_9B = 10` and an exact Bonsai profile table beside
  the unchanged 2.5 27B profile.
- 9B profile validation covers block 4096, widths `[4096, 12288]`, 16,384
  signs, canonical digest `b184319e…`, 201 forward names, PQ2_0 folded packing,
  no MTP block, and the `enable_thinking` / no-`reasoning_effort` template.
- Added `tests/bonsai2_9b_signs.h` to pin the reviewed 9B sign table in the
  host fixture.
- Focused gates run: `test-bonsai25-host`, `test-qwen35-host`,
  `test-qwen35-oracle`; real model metadata check remains opt-in through
  `DS4_BONSAI2_9B_PQ2_0_GGUF`.

## Task 4 Metal graph path

- Widened family-level Bonsai packed-tensor admission and RMSNorm gates to the
  9B variant; kept 27B-only MTP and `prefill_numerics` behavior exact.
- Added Metal oracle coverage for block-4096 transforms at widths 4096/12288,
  grouped GDN transform width 4096 with `hd=128, nk=16, rep=2`, transform
  refusals, and PQ2_0 products at K=4096/12288 across rows and token counts.
- Focused native gates run: `test-bonsai25-host`, `test-bonsai25-metal`,
  `test-bonsai25-mtp`; `test-bonsai25-mtp-metal` requires the pinned 27B model
  and was not run on this host.

## Task 6 sampling profiles

- Added the Bonsai 2 9B model-card sampling profiles: thinking
  `1.0/0.95/20/0/1.0` and non-thinking `0.7/0.80/20/0/1.5`
  (temperature/top-p/top-k/min-p/presence penalty), with explicit overrides
  winning including explicit zero.
- Native presence-penalty inspection found ds4 kept a full-reply bias. Added a
  Bonsai 2 9B-only 64-token ring window while keeping 27B and other models
  unchanged; `test-bonsai25-host` covers eviction and the 27B control.
- Focused gates: `test-bonsai25-host`, `test-bonsai25-metal`,
  `test-session-state`, and the model-free suite.


## Task 7 live harness and reference scaffold

- Added the environment-gated Metal live harness
  `tests/e2e/live/test_bonsai2_9b.py` and the pinned corpus/reference contract
  under `tests/e2e/bonsai2_9b/`.
- Added README and E2E fixture documentation for the 9B artifact, scope
  exclusions, 20K-context memory target, and live environment variables.
- Reference captures and tolerances remain pending live Metal execution; the
  checked-in reference is intentionally marked `captured: false` until Task 8.
