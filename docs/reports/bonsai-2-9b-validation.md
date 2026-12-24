# Bonsai 2 9B on Metal and CUDA Validation Report

Status: accepted for the pinned 9B PQ2_0 artifact on Metal and the pinned 9B PTQ1_0 artifact on CUDA. MTP, DFlash, vision, Q2_0 runtime fallback, Metal PTQ1_0, CUDA PQ2_0, KV quantization, and Tinypowers remain out of scope.

## Baseline

| Item | Value |
| --- | --- |
| Base stack | PR #90 head `008e242dfa4bc26385ce4ef495d5924d1e582f35` (contains #51 and #52) |
| Upstream ds4 pin | `f9d70f7b2b962523c4d93624d1ff1651153031df` |
| qwen35 patch count | 121 |
| Python | 3.14.10 |
| Compiler | Apple clang 21.1.8 in devenv; PrismML runtime built with AppleClang 21.0.0 |
| Host | macOS 27.3 (26C62), Apple M5 Max (40 cores, 128 GiB), Metal 4 |

## Target artifact and reference facts (Metal PQ2_0 baseline)

- Repository: `prism-ml/Ternary-Bonsai-2-9B-gguf` at revision
  `82265ccc78ddaac4700286a35e9badcc32376dd9`.
- Metal artifact: `Ternary-Bonsai-2-9B-PQ2_0.gguf`, 2,416,851,840 bytes,
  SHA-256 `7a89ab48f5038c704480f60781f9b8d4035351f5f6beb7d11fad80001fde23f9`.
- CUDA extension (§9): `Ternary-Bonsai-2-9B-PTQ1_0.gguf`, 1,997,486,976 bytes,
  SHA-256 `3561df7ac7d26a71ffa991ac2db740b10841c3a350aa2676ccd3ff5d428b4e8b`.
- Architecture: `qwen35`, 32 blocks, hidden 4096, FFN 12288, 16/4 heads,
  GDN rank 32, group count 16, state size 128, inner size 4096, conv kernel 4,
  full-attention interval 4, rope dim count 64 with sections `[11, 11, 10, 0]`,
  context 262144, vocab 248320.
- Tensor inventory: 427 tensors of F32 and PQ2_0 only on Metal; CUDA uses the
  same architecture with PTQ1_0 folded packing; no MTP/nextn block.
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
  signs, canonical digest `b184319e…`, 201 forward names, PQ2_0 folded packing
  (Metal acceptance point; CUDA PTQ1_0 is accepted by the §9 extension), no MTP block, and the `enable_thinking` / no-`reasoning_effort` template.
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
- Focused native gates run at Task 4 time: `test-bonsai25-host`,
  `test-bonsai25-metal`, `test-bonsai25-mtp`; `test-bonsai25-mtp-metal`
  requires the pinned 27B model and was not run then. Task 8 later ran it
  against the pinned 27B Metal artifact and recorded it below.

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
- At Task 7 time reference captures and tolerances remained pending live Metal
  execution. Task 8 captured them; the checked-in reference is now marked
  `captured: true`.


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
  native patches `0113` through `0120` and the agent changes.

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
- The 9B default prefill workspace was initially capped at 2048 tokens
  through the existing prefill-chunk machinery (patch `0117`) and then
  reduced to 256 tokens for the unified-memory target (patch `0120`), while
  preserving the 8192 default for 27B.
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
  passed: **7 passed in 32.81s** after the unified-memory patch (24.96s on
  the previous run). This covers exact variant 10 Metal identity,
  serial `PlainStep`, thinking/non-thinking sampling, prompt matrix and
  multi-turn behavior, native tool call, overrides and think budget,
  deterministic reference tokens, and save/new/switch/fork payload behavior
  with MTP/DFlash refusals.
- Final verification: `prek run --all-files` passed; `tests/ds4_tools_test.sh`
  passed 53/53; the model-free suite passed 599 tests at 100% branch coverage;
  `ds4-check --model qwen35` passed with a clean reconstruction; `git diff
  --check` passed.

### 20K-context memory

The unified-memory budget is model weights plus KV cache plus prefill/scratch
buffers. Process max RSS and peak footprint alone are not a unified-memory
measurement: the clean file-backed model mapping remains outside the process
footprint on macOS, so the earlier 1.06 GB RSS / 1.98 GB footprint conclusion
was corrected here.

With patch `0120`, the Bonsai 2 9B default prefill workspace is 256 tokens.
The native diagnostic at `ctx=20480` reports:

- `KV 0.63 GiB (raw 0.63 + compressed 0.00) + buffers 0.21 GiB + resident
  model 2.24 GiB = 3.08 GiB planned` (about 3307 MB).
- This is within the 3.1 GiB target; read as decimal 3.1 GB, the 3307 MB
  planned total is recorded as an observation within the accepted 3.5 GB
  band.
- The previous 2048-token workspace measured `4.19 GiB planned`, which
  exceeded the unified-memory target once the model mapping was included.

Measured process observations at `ctx=20480` after patch `0120`:

- Full Python/Satyrn probe: max RSS **429,998,080 bytes** (430 MB) and peak
  footprint **1,255,343,784 bytes** (1255 MB) for the default build; MPP
  enabled measured the same **430 MB** max RSS and **1255 MB** footprint.
- CLI 2056-token prefill: default max RSS 277 MB / footprint 1103 MB; MPP +
  tails max RSS 268 MB / footprint 1110 MB.
- MPP's load-time PQ2_0 binary16-fit check now reads bounded blocks through
  `pread` instead of faulting the whole model mapping into RSS; its full
  Python-probe max RSS fell from about 2.90 GB to 430 MB.

The 2294 MiB model mapping is still clean file-backed memory and is not
charged to the process footprint; the native planned 3.08 GiB is the unified
memory budget for acceptance.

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

### Unified-memory workspace and MPP scan (patch 0120)

- Reduced the 9B default prefill chunk from 2048 to 256 tokens; native planned
  unified memory at `ctx=20480` fell from **4.19 GiB** to **3.08 GiB**.
- Replaced the MPP fit scan's mapped-memory walk with bounded `pread` blocks,
  eliminating the ~2.9 GB load-time max-RSS spike.
- Host tests pin the 256-token default, small-tail behavior, and fit-scan
  refusals. The live Metal fixture passed 7 tests in 32.81s; native host,
  Metal, MTP, Qwen35 oracle, and 27B MTP Metal targets passed.
- Spot throughput after the 256-token workspace: prefill median 675 t/s
  (range 638–718) and decode median 109 t/s (range 105–113) over three runs
  on the same 2056-token prompt; MPP remains opt-in and its benefit is reduced
  by chunk alignment until a tile-aligned MPP schedule is added.

### CUDA PTQ1_0 port (patch 0121)

The user-approved CUDA extension adds the pinned 9B PTQ1_0 artifact on CUDA
while keeping the Metal PQ2_0 contract unchanged.

- Artifact: `Ternary-Bonsai-2-9B-PTQ1_0.gguf` from
  `prism-ml/Ternary-Bonsai-2-9B-gguf` at revision
  `82265ccc78ddaac4700286a35e9badcc32376dd9`, 1,997,486,976 bytes, SHA-256
  `3561df7ac7d26a71ffa991ac2db740b10841c3a350aa2676ccd3ff5d428b4e8b`.
- Native change: the exact 9B profile accepts PTQ1_0 folded weights on CUDA
  and keeps PQ2_0 as the Metal contract. CUDA tests cover block-4096
  transforms at widths 4096/12288, grouped GDN permutations, PTQ1_0 products
  at those widths, and refusal of the 1024-only fused stage fallback. The
  host suite adds the real 9B PTQ1_0 metadata/fingerprint/template check.
- Host: RunPod Secure Cloud `EUR-IS-2`, pod `5sywpqktwbc7b1`, NVIDIA GeForce
  RTX 4090 24 GB (`sm_89`), driver `595.112.13`, CUDA 12.8.1, GCC 13.3.0,
  image `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`.
- Build/tests: `uv sync --frozen`; `CUDA_ARCH=sm_89 uv run --frozen ds4py
  build --src "$PWD/.ds4/tree" --backend cuda --out /workspace/ds4cuda`;
  `test-bonsai25-host` with `DS4_BONSAI2_9B_PTQ1_0_GGUF` passed;
  `test-bonsai25-cuda` passed including the new 9B cases.
- Live Satyrn Metal/CUDA fixture with `BONSAI2_9B_BACKEND=cuda`,
  `BONSAI2_9B_MODEL=.../Ternary-Bonsai-2-9B-PTQ1_0.gguf`,
  `SATYRN_TEST_LIB=/workspace/ds4cuda/libds4.so`, `BONSAI2_9B_CONTEXT=20480`:
  **7 passed in 50.68s**. All five reference prompts matched the recorded
  PrismML token captures with zero mismatches.
- CUDA memory at `ctx=20480`: `KV 0.63 GiB + buffers 0.21 GiB + resident
  model 1.85 GiB = 2.69 GiB planned` (about 2888 MB).
- CUDA spot benchmark on the RTX 4090, 2056-token prompt, 256 greedy tokens,
  `ctx=3072`: prefill median **3863 tok/s** (`3744-3901`, n=3); generation
  median **199 tok/s** (`197-200`, n=3).
- The 9B block-4096 transform uses the standalone transform plus PTQ1_0
  product on CUDA; the fused 1024-wide FWHT/planar-Q8 stage remains
  unchanged and is refused for block 4096.

### Scope and remaining limitations

- MTP/DFlash, vision, `reasoning_effort`, Q2_0 runtime fallback, Metal
  PTQ1_0, CUDA PQ2_0, KV quantization, and Tinypowers are not supported for
  Bonsai 2 9B in this cycle. PTQ1_0 is supported on CUDA and PQ2_0 on Metal.
- The 27B host, Metal, and built-in MTP Metal regression targets passed with
  the pinned PQ2_0 MTP artifact.
- Per-token log-probability comparison against the PrismML capture is not
  exposed by `ds4py`; token parity is asserted exactly and the PrismML
  log-probabilities remain recorded in the reference contract.
