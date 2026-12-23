# Bonsai 2 9B on Metal Validation Report

Status: accepted for the pinned Metal PQ2_0 artifact. Live Metal evidence is recorded below. MTP, DFlash, vision, PTQ1_0/Q2_0 runtime support, CUDA, KV quantization, and Tinypowers remain out of scope.

## Baseline

| Item | Value |
| --- | --- |
| Base stack | PR #90 head `008e242dfa4bc26385ce4ef495d5924d1e582f35` (contains #51 and #52) |
| Upstream ds4 pin | `f9d70f7b2b962523c4d93624d1ff1651153031df` |
| qwen35 patch count | 119 |
| Python | 3.14.10 |
| Compiler | Apple clang 21.1.8 in devenv; PrismML runtime built with AppleClang 21.0.0 |
| Host | macOS 27.3 (26C62), Apple M5 Max (40 cores, 128 GiB), Metal 4 |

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


## Task 8 live Metal reference and acceptance gates

### Approval and identity

- The user approved Task 8 live model/GPU work on 2026-12-23.
- Downloaded artifact: `Ternary-Bonsai-2-9B-PQ2_0.gguf` from
  `prism-ml/Ternary-Bonsai-2-9B-gguf` at revision
  `82265ccc78ddaac4700286a35e9badcc32376dd9`; `shasum -a 256` returned
  `7a89ab48f5038c704480f60781f9b8d4035351f5f6beb7d11fad80001fde23f9`.
- Reference runtime: PrismML llama.cpp release `prism-b12389-d9963a7`,
  version `0.7.0-dev (build 12389, commit d9963a723)`, commit
  `d9963a723f05424ff5608f6484d07d3b9f70c1c1`, built with AppleClang 21.0.0 for
  Darwin arm64.
- Branch chain: PR #90 head `008e242dfa4bc26385ce4ef495d5924d1e582f35` plus the
  native patches `0113` through `0118` and the agent changes.

### Reference capture

The PrismML server ran on Metal with the exact artifact:

```bash
llama-server -m "$HOME/models/Ternary-Bonsai-2-9B-PQ2_0.gguf" \
  --host 127.0.0.1 --port 18089 -ngl 99 -fa on -c 20480 --jinja
```

KV cache quantization was left at the default (f16). Each capture used the
greedy `/completion` request with the exact ds4-tokenized prompt IDs recorded
in `tests/e2e/bonsai2_9b/reference.json` (the system preamble includes the
empty Qwen tool block), `temperature: 0`, `seed: 1`, `repeat_penalty: 1.0`,
`repeat_last_n: 64`, and `n_probs: 1`, with the model-card presence penalty
(`1.0` thinking, `1.5` non-thinking). The trailing EOS token is stripped from
the stored capture tokens. Capture lengths are 24/24/18/64/24 tokens for
`ordinary`, `thinking`, `non-thinking`, `native-tool`, and `multi-turn`.

`reference.json` records `captured: true`, runtime/build identity, prompt token
IDs, tokens, selected log-probabilities, model SHA-256, and the pre-recorded
tolerances (`max_token_mismatches: 0`, `max_abs_logprob_delta: 0.12`).
PrismML selected log-probabilities are recorded from the reference runtime.
`ds4py` does not expose per-token log-probabilities to the live harness, so
the Satyrn live reference gate asserts token parity within the zero-mismatch
tolerance and validates the recorded log-probability contract structurally;
the log-probability delta remains a recorded tolerance for engines that
expose it.

### Native fixes found by the live gates

- The 9B presence-penalty window now seeds from the last 64 prompt tokens when
  generation begins, matching llama.cpp. Before this fix, `native-tool` and
  `multi-turn` diverged from the reference. Patch `0116`; the host test covers
  prompt seeding and eviction.
- The 9B default prefill workspace is capped at 2048 tokens through the
  existing prefill-chunk machinery (patch `0117`), keeping the 20K-context
  process within the memory target while preserving the 8192 default for 27B.
- Dense qwen35 sessions no longer enter the Qwen4 PLE prefetch path (patch
  `0118`); that path has no PLE n-gram table for Bonsai and previously failed
  when a prompt crossed the chunk boundary. A 4889-token prompt succeeded with
  the default 2048 chunk after the fix.

### Gate results

- Reconstructed build: `ds4-check --model qwen35 --build --backend metal`
  passed; the only warnings were the existing unused `qwen4_graph_hc_ok`,
  `qwen4_graph_ple_conv_ok`, and `g_bw_generic_calls` warnings.
- Native host/Metal/27B regression binaries in the reconstructed tree:
  `test-bonsai25-host`, `test-bonsai25-metal`, `test-bonsai25-mtp`,
  `test-qwen35-host`, and `test-qwen35-oracle` passed. The host run with
  `DS4_BONSAI2_9B_PQ2_0_GGUF` set reported `real 9B PQ2_0
  metadata/fingerprint/template check passed`.
- `test-bonsai25-mtp-metal` passed against the pinned 27B Metal artifact
  `Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf` (SHA-256
  `ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23`) with
  `BONSAI25_MTP_MODEL` set: `all Bonsai 2.5 built-in MTP metal tests passed`.
- Live Satyrn Metal fixture (context 20480):
  `BONSAI2_9B_BACKEND=metal BONSAI2_9B_MODEL=... SATYRN_TEST_LIB=... BONSAI2_9B_CONTEXT=20480
  devenv shell -- uv run --frozen pytest tests/e2e/live/test_bonsai2_9b.py -q`
  passed: **7 passed in 24.96s** (21.29s on an earlier run). This covers exact variant 10 Metal identity,
  serial `PlainStep`, thinking/non-thinking sampling, prompt matrix and
  multi-turn behavior, native tool call, overrides and think budget,
  deterministic reference tokens, and save/new/switch/fork payload behavior
  with MTP/DFlash refusals.
- Final verification: `prek run --all-files` passed; `tests/ds4_tools_test.sh`
  passed 53/53; the model-free suite passed 599 tests at 100% branch coverage;
  `ds4-check --model qwen35` passed with a clean reconstruction; `git diff
  --check` passed.

### 20K-context memory

Method: a Python process opened the pinned 9B model with `satyrn_agent.open`
(`backend="metal"`, `lib=~/.ds4py/lib/libds4.dylib`, `ctx=20480`, `seed=1`,
`think=ThinkMode.NONE`), prepared `"Reply with exactly: OK"`, and generated up
to 8 tokens; the process ran under `/usr/bin/time -l` inside `devenv shell`
with the default 9B configuration.

Observed:

- Native memory diagnostic: `KV 0.63 GiB (raw 0.63 + compressed 0.00) +
  buffers 1.32 GiB + resident model 2.24 GiB = 4.19 GiB planned`; prefill cap
  2048 tokens. This is ds4's conservative planned allocation report.
- Measured process peak: maximum resident set size **1,061,126,144 bytes**
  (0.988 GiB; 1.061 GB decimal) and peak memory footprint **1,974,994,864
  bytes** (1.839 GiB; 1.975 GB decimal).
- The 3.1 GB target is met by the measured process peaks; no 3.5 GB exception
  is required. For comparison, the earlier default 8192-token workspace
  measured 3,226,763,264 bytes RSS and 4,443,737,616 bytes peak footprint
  before patch `0117`.

### Post-live 9B optimizations (patch 0119)

Two follow-up optimizations are recorded in patch `0119`:

- **Shared Bonsai transforms.** Same-width, same-transform-mode projections
  now transform one activation buffer once: GDN `qkv` + `gate`, full-attention
  `q`/`k`/`v`, and FFN `gate` + `up`. The transform launches per decode token
  fell from **201 to 129**, and the existing scratch buffer is reused with no
  new allocation.
- **No 2–8 token prefill tail.** Chunk scheduling now leaves nine tokens in
  the last chunk instead of a 2–8 token remainder for Bonsai 2 9B, avoiding
  the slow coefficient kernel on tiny tails. Other model variants keep their
  existing chunking.

Measured on the same Apple M5 Max with the 2056-token prompt, 256 greedy
tokens, and `ctx=3072`:

| Metric | Before | After |
| --- | ---: | ---: |
| Prefill tok/s (median, range) | 678.78 (641.97–697.73) | 720.66 (705.13–730.85) |
| Decode tok/s (median, range) | 100.28 (94.41–103.81) | 111.81 (110.81–112.86) |
| Transform launches per decode token | 201 | 129 |

Greedy 64-token output was byte-identical before and after on both the
2048-token and 2056-token prompts. The live Satyrn Metal fixture passed
**7 tests in 24.45s**; native host/Metal/MTP and Qwen35 oracle targets passed,
including `test-bonsai25-mtp-metal` against the pinned 27B PQ2_0 MTP artifact.
The TensorOps MPP routes remain opt-in and are not enabled by this patch.

### Scope and remaining limitations

- MTP/DFlash, vision, `reasoning_effort`, PTQ1_0/Q2_0 runtime fallback, CUDA,
  KV quantization, and Tinypowers are not supported for Bonsai 2 9B in this
  cycle.
- The 27B host, Metal, and built-in MTP Metal regression targets passed with
  the pinned PQ2_0 MTP artifact.
- Per-token log-probability comparison against the PrismML capture is not
  exposed by `ds4py`; token parity is asserted exactly and the PrismML
  log-probabilities remain recorded in the reference contract.
