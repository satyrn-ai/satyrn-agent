# Bonsai 2 9B on Metal and CUDA

| | |
| --- | --- |
| Date | 2026-12-23 |
| Status | Accepted and implemented; see validation report |
| Request | Add Bonsai 2 9B support to Satyrn Agent as the next coding-agent model |
| Target backend | macOS Metal; CUDA PTQ1_0 extension in §9 |
| Target artifact | `prism-ml/Ternary-Bonsai-2-9B-gguf` / `Ternary-Bonsai-2-9B-PQ2_0.gguf` (Metal); `Ternary-Bonsai-2-9B-PTQ1_0.gguf` (CUDA extension) |
| Base stack | PR #90 head `008e242dfa4bc26385ce4ef495d5924d1e582f35` (contains #51 and #52) |
| Memory goal | Peak process memory at 20,480 context of 3.1 GB or less; up to 3.5 GB accepted |

## 1. Intent

Satyrn Agent should run Ternary Bonsai 2 9B as a first-class dense qwen35
model on Metal, using the 2.42 GB PQ2_0 artifact and the reviewed Bonsai Metal
stack from PRs #51, #52, and #90. The model is intended to replace plain Pi as
a coding-agent model in a small unified-memory footprint, with 20K context and
no dependency on `satyrn-evals`.

The named `PTQ1_0.gguf` artifact is retained as the model reference, but this
cycle delivers the PQ2_0 artifact on Metal. PTQ1_0 remains outside Satyrn's
Metal runtime, as it already is on the #90 stack.

## 2. Goals, non-goals, and anti-goals

### Goals

1. Load and run the exact pinned `Ternary-Bonsai-2-9B-PQ2_0.gguf` on Metal
   through a new exact Bonsai 2 9B native profile.
2. Share the existing dense qwen35 graph, Bonsai Metal transforms, and PQ2_0
   weight-product/prefill/decode code. Do not duplicate the Bonsai graph.
3. Add Satyrn agent behavior for the 9B family: serial decode only, no MTP or
   DFlash, model-card sampling defaults for thinking and non-thinking modes,
   and no `reasoning_effort` exposure.
4. Preserve all Bonsai 2.5 27B behavior on the #90 stack, including its exact
   fingerprint, required template contract, MTP defaults, CUDA tests, and
   recorded Metal gates.
5. Pin the artifact, template, fingerprint, and reference evidence, and add
   portable and live Metal gates. Measure and report 20K-context memory against
   the 3.1 GB target.

### Non-goals

- PTQ1_0 or Q2_0 9B runtime support on Metal. Q2_0 may be used only as an
  external reference-oracle artifact.
- Built-in MTP, DFlash, DFlash2, or any speculative decoding for Bonsai 2 9B.
- Vision, mmproj loading, image input, or PDF input.
- ROCm, Vulkan, SYCL, CPU-only inference, or other Bonsai 2 sizes. CUDA
  PTQ1_0 is added by §9.
- KV-cache quantization, cache-format changes, or other memory reductions
  beyond the existing f16 cache. The accepted memory target does not require
  them.
- A new public sampling schema, config field, or CLI surface unless a required
  model-card default cannot be expressed through existing sampling overrides.
- Tinypowers workflow enforcement from issues #41–#45: host test running,
  write allowlists, repeated-failure test revision, and surviving failed-fix
  lists are separate work.
- `satyrn-evals` integration.

### Anti-goals

- Treating `general.architecture = qwen35` or the Bonsai transform metadata as
  sufficient identity. A profile mismatch must fail loading, not fall back to
  27B or plain Qwen.
- Accepting the 9B PTQ1_0, Q2_0, MTP, or other-size artifacts as the supported
  9B target by accident.
- Changing the 2.5 27B fingerprint, template requirement, or MTP policy to make
  the 9B share a code path.
- Weakening 27B numerical tests or using a 27B fixture as 9B evidence.
- Declaring support from load success or plausible text alone.
- Claiming 20K-context memory compliance without a recorded measurement.

## 3. Approaches considered

### 3.1 CUDA PTQ1_0 on `origin/main`

Uses the named 2.00 GB PTQ1_0 artifact and existing CUDA PTQ1_0 kernels. It is
the least new native work for a CUDA target, but does not run on the Apple
target where the Metal work was reviewed.

### 3.2 Metal PTQ1_0 on the #90 stack

Uses the named artifact on Metal, but the #90 stack explicitly refuses PTQ1_0
on Metal. It would require new Metal PTQ1_0 product kernels and their own
numerical and performance gates before the 9B profile work could begin.

### 3.3 Metal PQ2_0 on the #90 stack — selected

Uses the #90 Metal stack's already-reviewed Q2_0/PQ2_0 graph, transforms, and
products. The 9B artifact differs from 27B in profile metadata and dimensions,
but its runtime path is the shared Bonsai PQ2_0 path. This adds the exact 9B
identity and agent integration without new packing kernels, stays within the
accepted 3.1–3.5 GB target, and keeps the 27B stack as the base.

## 4. Confirmed artifact and fingerprint facts

The following values were read from the GGUF header and model card; Stage 0
locks them into the reference contract before implementation:

- Repository revision: `prism-ml/Ternary-Bonsai-2-9B-gguf` at
  `82265ccc78ddaac4700286a35e9badcc32376dd9`.
- Supported artifact: `Ternary-Bonsai-2-9B-PQ2_0.gguf`, 2,416,851,840 bytes,
  SHA-256 `7a89ab48f5038c704480f60781f9b8d4035351f5f6beb7d11fad80001fde23f9`.
- Model family metadata: `qwen35`, 32 blocks, hidden 4096, FFN 12288,
  16 attention heads / 4 KV heads, head dim 256, GDN rank 32, group count 16,
  state size 128, inner size 4096, conv kernel 4, full-attention interval 4,
  rope dim count 64 with sections `[11, 11, 10, 0]`, context 262144, vocab
  248320.
- Tensor inventory: 427 tensors, types F32 and PQ2_0 (142 only); 24 linear
  blocks and 8 full-attention blocks; no `blk.32`/nextn block and no
  `nextn_predict_layers`.
- Bonsai metadata: `prism.hadamard.version = 1`, `block_size = 4096`, widths
  `[4096, 12288]`, 16,384 sign values, 201 forward weight names, inverse
  `["token_embd.weight"]`, `gdn_v_grouped = true`, untied `output.weight`.
- Canonical sign-table digest:
  `b184319e261905c9eec44b34a74aabfeaf52d0e078ff41bed83b061a34fb18fd`.
- Chat template SHA-256:
  `a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715`.
  It exposes `enable_thinking`; it does not expose `reasoning_effort`.
- Sampling metadata: thinking defaults temperature 1.0, top-p 0.95, top-k 20,
  min-p 0.0. The model card adds presence penalty 1.0 in thinking mode and a
  non-thinking profile of temperature 0.7, top-p 0.80, top-k 20, min-p 0.0,
  presence penalty 1.5, with a 64-token penalty window and repetition penalty
  off in both modes.

These values differ from the 2.5 27B profile (block 1024, widths
`[5120, 6144, 17408]`, 28,672 signs, 401 weights, required
`reasoning_effort` template). They are a distinct profile, not an alias.

## 5. Design

### 5.1 Base and scope

Work is stacked on the reviewed #90 head
`008e242dfa4bc26385ce4ef495d5924d1e582f35`. If #51, #52, and #90 merge
before implementation starts, use the merged equivalent and keep the same
scope. Do not change CUDA sources, PTQ1_0 behavior, or existing 27B reference
values.

The runtime supports only the pinned 9B PQ2_0 artifact on Metal. The 9B PTQ1_0
and Q2_0 artifacts and the separate PQ2_0-MTP artifact are rejected with clear
profile/packing diagnostics. Q2_0 can be used out of tree as a stock llama.cpp
oracle.

### 5.2 Native identity and exact profile

Add a new native variant `DS4_VARIANT_BONSAI2_9B = 10`; keep
`DS4_VARIANT_BONSAI25 = 9` unchanged. Add a family-wide Bonsai predicate for
graph kennels, graph allocation, tensor-type admission, transforms, and RMSNorm
paths that legitimately serve both 27B and 9B. Keep 27B-only checks exact:
built-in MTP, the `reasoning_effort` template requirement, 27B sampling
behavior, and any 27B-only prefill tuning defaults.

Replace the inline 27B fingerprint constants with a small exact Bonsai profile
table. Each profile owns:

- variant identity;
- allowed architecture dimensions and required tensor names/shapes/types;
- allowed weight packing(s) and backend capabilities;
- Hadamard block size, sign widths, sign count, canonical sign digest, and
  forward/inverse weight rules;
- whether `gdn_v_grouped` is required;
- whether an MTP block is allowed or required;
- chat-template capability requirements (for 9B: `enable_thinking` present and
  `reasoning_effort` not required);
- whether a HADAMARD profile requires `reasoning_effort`;
- sampling profile identity and MTP capability.

The 9B profile accepts exactly the metadata, sign table, and PQ2_0 tensor
inventory above. `bonsai25_load_signs` and the runtime sign table storage are
generalized from the 27B three-width constant to a bounded profile width list;
the existing 27B profile still validates the identical three widths, block
size, and digest. Unknown Bonsai metadata, an unmatched profile, a wrong
sign digest, a non-PQ2_0 weight type on Metal, a missing required weight, or a
9B file carrying an MTP head fails loading with a profile-specific diagnostic.

The Metal generic transform already accepts power-of-two blocks up to 4096,
so the 9B `block_size = 4096` and widths 4096/12288 use the existing generic
kernel path. The 1024-wide register transform remains the 27B optimization.
The Bonsai product and `kernel_mul_mm` prefill paths remain shared; no new
packing codec is introduced. If 9B profiling identifies a transform bottleneck,
a wider specialized transform is an optional follow-up, not a correctness
requirement.

### 5.3 Agent behavior

Add `ModelFamily.BONSAI2_9B` mapped from native variant 10.

- **Decode:** serial `PlainStep` only. `mtp=auto|off` resolve to off without
  requiring MTP bindings; `mtp=on` and `/mtp on` fail clearly. `dflash=on` and a
  DFlash drafter path fail clearly. MTP metrics/status are not exposed for
  this family.
- **Thinking:** `enable_thinking` works through the existing think mode and
  think-budget hooks. `ReasoningEffort` remains unsupported for 9B because the
  template does not expose it; explicit `--reasoning-effort` fails through the
  existing capability/template checks, and unset effort leaves existing think
  behavior unchanged.
- **Sampling:** apply the model-card profiles by resolved think mode when the
  user did not override those values:
  - thinking: temperature 1.0, top-p 0.95, top-k 20, min-p 0.0, presence
    penalty 1.0;
  - non-thinking: temperature 0.7, top-p 0.80, top-k 20, min-p 0.0, presence
    penalty 1.5;
  - repetition penalty 1.0 (off) in both modes; presence-penalty window 64.

  Explicit CLI/config sampling values win, including an explicit presence
  penalty of 0.0. The existing Bonsai 2.5 rule that non-thinking mode requires
  an explicit sampling profile remains 27B-only; the 9B uses its documented
  non-thinking profile. Confirm the native sampler's presence-penalty window
  matches 64 tokens; if it does not, add the narrow 9B profile setting rather
  than changing other families.
- **Payload/session behavior:** existing plain qwen35 payload/session controls
  apply; live acceptance covers save/restore/fork and continued generation.

No new public config schema field is planned. If implementation finds that a
required default cannot be expressed internally, stop and revise the design
before extending the public schema.

### 5.4 Reference contract and tests

Create a Bonsai 2 9B reference contract in the repository with a new family
directory rather than weakening or overloading the 27B `bonsai25` contract.
It reuses shared scalar, hash, sampling, target-identity, and transform
validators. Pin:

- repository revision, filename, size, and SHA-256;
- chat-template SHA-256 and rendered thinking/non-thinking behavior;
- full metadata and tensor inventory, including Bonsai transform and sign
  fingerprint;
- fixed prompt cases for ordinary text, thinking, non-thinking, native tool
  call, and multi-turn conversation;
- reference captures from the pinned PrismML release recorded in the Stage 0
  report on the live Metal host, with runtime/build/hardware identity and
  tolerances derived before implementation assertions are fixed.

Native tests cover exact 9B profile acceptance and rejection: wrong block,
widths, sign digest, tensor shape/type, PTQ1_0/Q2_0 runtime attempt, MTP head,
missing template capability, and plain-Qwen fallback attempts. Independent
double-precision Metal tests cover block-4096 forward/inverse/grouped
transforms and PQ2_0 products at 9B widths (K = 4096 and 12288) and relevant
row counts, plus fault injections that must fail. Existing 27B host, Metal,
MTP, and CUDA tests remain regression gates.

Model-free agent tests cover variant mapping, family policy, serial decode,
MTP/DFlash refusals, reasoning-effort refusal, sampling profiles and explicit
overrides, presence-penalty behavior, think-budget interaction, config
validation, and the unchanged 27B behavior. The complete portable suite keeps
the repository's 100% branch coverage gate.

### 5.5 Live Metal acceptance

Run only after explicit approval for live model/GPU work. On a recorded Apple
Silicon host:

1. Reconstruct the series and build with the explicit Metal backend.
2. Hash-check the exact 9B PQ2_0 artifact and assert the native variant and
   backend.
3. Run the fixed prompt suite in thinking and non-thinking modes, native tool
   calls, multi-turn, sampling overrides, and think-budget closing.
4. Compare deterministic outputs and recorded log-probability/token evidence
   against the Stage 0 reference within the frozen tolerances.
5. Run plain session payload/fork checks.
6. Measure peak process memory at `ctx=20480`; require at most 3.1 GB, with up
   to 3.5 GB accepted only if recorded as the observed target exception.
7. Run the existing 27B Bonsai Metal regression gates and the repository's
   static, shell, and model-free gates.

Peak memory is measured and reported, not inferred from the reference CUDA
numbers. Full live evidence is recorded in
`docs/reports/bonsai-2-9b-validation.md`; the unified-memory budget includes
model, KV, and prefill/scratch buffers, not process footprint alone because
the clean file-backed model mapping is not charged to macOS process
footprint. On the recorded Apple M5 Max host the exact 9B artifact at
`ctx=20480` reports 3.08 GiB planned with the 256-token 9B prefill workspace
(patch `0120`), within the 3.1 GiB target.

## 6. Constraints

- Follow `AGENTS.md`: use devenv and the locked `uv` workflow, the patch-series
  workflow, `tools/ds4-cuda.sh` only for CUDA, and the repository static,
  shell, and model-free gates.
- Keep the #90 Metal stack's 27B behavior and tests unchanged.
- No MTP/DFlash, vision, Metal PTQ1_0, CUDA PQ2_0, or KV-quantization work
  is added to this cycle; the CUDA PTQ1_0 extension is recorded in §9.
- No live model/GPU/RunPod work, commits, pushes, or issue creation before the
  design is approved and the user authorizes live work.
- Do not modify the `satyrn-evals` worktree.

## 7. Verification and completion

The project is complete when the pinned 9B PQ2_0 artifact loads as the exact
9B Bonsai profile on Metal, serial thinking/non-thinking agent sessions pass
the prompt and tool matrix, 27B regressions pass, all portable gates pass, the
live Metal memory and reference gates are recorded in a validation report, and
the documentation states that MTP, DFlash, vision, Metal PTQ1_0, CUDA PQ2_0,
Q2_0 fallback, and Tinypowers remain out of scope, while §9 records the CUDA
PTQ1_0 extension.

## 8. Builder discretion

The builder may choose:

- the exact native profile-table representation and file placement within the
  qwen35 patch series;
- whether new host/Metal test binaries are separate or extend the existing
  Bonsai test targets, provided 27B coverage is not weakened;
- exact reference prompt count and capture format within the required prompt
  coverage;
- whether to add a wider transform optimization after 9B correctness and
  measurements, provided it does not change numerics.

The builder must not change the selected artifact, backend, profile identity,
no-MTP/DFlash scope, memory target, or 27B contract without a design revision.

## 9. Post-design CUDA PTQ1_0 extension

After the Metal acceptance, the user approved extending Bonsai 2 9B to CUDA
with the pinned `Ternary-Bonsai-2-9B-PTQ1_0.gguf` artifact (1,997,486,976
bytes, SHA-256
`3561df7ac7d26a71ffa991ac2db740b10841c3a350aa2676ccd3ff5d428b4e8b`). The
exact 9B profile now requires PQ2_0 on Metal and PTQ1_0 on CUDA; block-4096
transforms and PTQ1_0 products are covered by CUDA tests, and the live
Satyrn fixture passes on an RTX 4090 with zero reference token mismatches.
The remaining exclusions above (MTP/DFlash, vision, KV quantization, Q2_0
fallback, and the Metal PTQ1_0/CUDA PQ2_0 cross-packings) stay in force.
