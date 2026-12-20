# Bonsai 2.5 27B on Metal and CUDA

| | |
| --- | --- |
| Date | 2026-11-29 |
| Status | In review; Metal and CUDA consumer functional and live gates recorded, datacenter/Blackwell CUDA live gate pending matching hardware |
| Request | Support the Bonsai demo's default Bonsai 2.5 27B configuration in Satyrn Agent on macOS Metal and NVIDIA CUDA |
| Related evaluation | [satyrn-agent#46](https://github.com/satyrn-ai/satyrn-agent/issues/46), used as a source of hypotheses rather than requirements |
| Reference model repository | `prism-ml/Ternary-Bonsai-2.5-27B-GGUF` |
| Reference runtime | `PrismML-Eng/llama.cpp` at `41c86f7d6d0ab27c5d0529958d7ee7aa3091309f` (`prism-b12220-41c86f7`) |

## 1. Intent

Satyrn Agent should run Bonsai 2.5 27B as a first-class dense qwen35-derived
model on both Metal and CUDA. The final target is the Bonsai demo's default
configuration, not merely the upstream-compatible Q2_0 variant:

- Metal: `Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf`.
- CUDA: `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf`.
- Built-in multi-token-prediction (MTP) drafting enabled by default on both
  backends, using the demo's backend-specific settings as the starting policy.

This is a native ds4 engine port plus Satyrn Agent integration. It preserves
Satyrn's existing engine, session, tool, persistence, and think-budget behavior.
PrismML's llama.cpp is a reference and test oracle, not the production runtime.

The work is staged because graph correctness, custom weight kernels, and MTP
verification have different failure modes. A stage may land only with its own
correctness evidence. Full support cannot be declared until the live Metal and
CUDA acceptance gates pass.

## 2. Goals, non-goals, and anti-goals

### Goals

1. Load and run the exact default MTP checkpoints listed above on their
   respective backends.
2. Implement the Bonsai Hadamard/sign-flip graph transformations and validate
   them independently of weight decoding.
3. Implement PQ2_0 on Metal and PTQ1_0 on CUDA, including the batch ranges used
   by prompt processing and multi-row verification.
4. Use Q2_0 and stock llama.cpp as an internal correctness scaffold for the
   model graph. Q2_0 is not the final product target.
5. Implement Bonsai's built-in, one-layer MTP draft graph and target
   verification on Metal and CUDA.
6. Preserve deterministic output between MTP-off and MTP-on decoding in the
   same ds4 build at temperature zero.
7. Integrate Bonsai sampling, thinking, and MTP controls with Satyrn Agent
   without weakening existing Qwen DFlash behavior.
8. Pin model revisions and hashes, record reference evidence, and add repeatable
   native and agent-level acceptance gates for both backends.

### Non-goals

- Vision, mmproj loading, image input, and PDF input.
- ROCm, Vulkan, SYCL, CPU-only Bonsai inference, and other Bonsai families or
  model sizes.
- A guaranteed 262K-token context gate. The implementation must not artificially
  lower the model metadata limit, but live acceptance uses practical context
  sizes recorded in the validation report.
- Matching PrismML's advertised throughput or speedup on different hardware.
  Measure and publish results instead of treating vendor numbers as acceptance
  criteria.
- Cross-model KV handoff, contrastive decoding, mixed-precision splicing,
  span-only unverified decoding, session batching, or Metal 4 optimization.
- Retraining or validating the existing Qwen DFlash sidecar against Bonsai.
- Replacing Satyrn's ds4 runtime with a llama.cpp server or library.

### Anti-goals

- Declaring support because a GGUF opens or produces plausible text.
- Treating matching `general.architecture = qwen35` metadata as proof that the
  existing graph is correct for Bonsai.
- Making Q2_0 the silently substituted runtime artifact when a default packing
  fails.
- Reusing the Qwen DFlash sidecar as a substitute for the built-in MTP head.
- Weakening numerical tests, using production dequantization as its own test
  oracle, or accepting only finite logits as evidence of correctness.
- Hand-editing exported patches or introducing a second build system.
- Adding speculative follow-up features from issue #46 to the critical path.

## 3. Approaches considered

### 3.1 Staged native ds4 support — selected

First establish a reference and tensor inventory, then prove the graph through
Q2_0, then add the default packings with MTP disabled, and finally enable MTP
and complete agent acceptance.

This keeps the requested final behavior while providing independent correctness
gates. It also permits an informed stop after ordinary decoding if MTP proves
disproportionate; that outcome would be documented as partial support, not full
completion.

### 3.2 Full native implementation as one change

Port graph transforms, both custom packings, MTP, and agent controls together.
This has the same final architecture but couples independent numerical and
runtime risks. It was rejected because a failure would be difficult to localize
and there would be no trustworthy intermediate release.

### 3.3 Integrate the PrismML llama.cpp runtime

Use the reference runtime directly to obtain existing Metal, CUDA, packing, and
MTP support. This was rejected because it introduces a second production engine
and does not naturally preserve Satyrn's ds4 bindings, native controls, patch
workflow, and runtime behavior. It remains a separate architectural proposal if
native support is later abandoned.

## 4. Established constraints and hypotheses

### Constraints

- The ds4 pin remains `5379c1c9ac315f1540371b06a3db88491d4059ff`; rebasing ds4
  is outside this project.
- All production engine changes ship through the repository's patch-series
  workflow. ds4-py owns build behavior and `Makefile.lib`.
- Bonsai is a dense qwen35-derived model. Its implementation belongs in
  `patches/qwen35/`, which is the architecture-family series; new source files
  and patch subjects must identify Bonsai-specific behavior clearly. This
  avoids adding model-prefix dependency semantics to the patch tools.
- Every new patch carries the required `Upstream:`, `Retire-when:`, and
  `Carried-commits:` trailers. Reference-source provenance must be recorded
  where algorithms are ported from PrismML.
- CUDA uses the existing opt-in CUDA 12.9 devenv path. `sm_86` is the initial
  build/test architecture because it is the repository's established CUDA gate;
  any additional live hardware architecture is recorded explicitly.
- Model-backed tests use pinned Hugging Face revisions and SHA-256 hashes.
  Portable tests never require the multi-gigabyte checkpoints.
- Schema changes regenerate both generated TypedDict jobs and the scenario
  types. Runtime validation remains handwritten; no Pydantic models,
  TypeAdapter, or TypeGuard are introduced.
- Existing Qwen Metal, CUDA, DFlash, snapshot, and agent tests are regression
  gates. They must not be weakened to accommodate Bonsai.

### Hypotheses to verify before the port

Issue #46 and PrismML's documentation provide hypotheses, not all of them
verified. Stage 0 must establish:

- Exact GGUF metadata, chat template, tensor names, shapes, and types for all
  three packings, including every higher-precision and MTP-only tensor.
- Which matrices require forward or inverse Hadamard transforms, their block
  sizes, sign-flip tensors, and any tied-output exceptions.
- Whether the three packings decode to equivalent weights within documented
  numerical expectations.
- The exact MTP tensor contract, cache requirements, draft-head vocabulary
  mapping, and backend-specific draft settings.
- The Bonsai 2.5 chat and thinking contract, including the default `xhigh`
  reasoning effort and the user-selectable `medium` effort. Reference evidence
  must show how both values render in the chat template; `low` is unsupported.
- Reference behavior and numerical tolerances on the actual test hardware.
  Cross-engine full-model tolerances are derived from reference runs before
  implementation assertions are fixed; they are not relaxed afterward to make
  a failing implementation pass.

## 5. Design

### 5.1 Stage 0: reference baseline and inventory

Use the pinned PrismML runtime and a stock llama.cpp release that supports
Bonsai Q2_0 (b11556 or newer, pinned exactly in the validation report). Create
`docs/reports/bonsai-2-5-27b-validation.md` with the reference inventory and
results containing:

- Model repository revisions, filenames, sizes, and SHA-256 hashes for Q2_0,
  PQ2_0 MTP, and PTQ1_0 MTP.
- Handwritten closed `TypedDict` models and `TypeIs` validators for the reference
  and live corpus documents. Shared scalar/list, SHA-256, sampling, and target
  identity validators live in `tests/e2e/corpus.py`; Bonsai composes them rather
  than duplicating them and adds only its domain-specific validation.
- Complete tensor and transform inventories, with MTP-only entries identified.
  Record the exact metadata and required transform/sign-tensor fingerprint that
  distinguishes Bonsai from Qwen with or without an MTP block.
- Reference commands, hardware, driver/toolkit versions, context sizes, and
  sampling parameters.
- Immutable build identity and environment: runtime commit, exact CMake flags,
  compiler and CCCL versions, and per-backend environment. For the testing CUDA
  build, include `-DGGML_CUDA=ON`, `-DGGML_CUDA_CCCL_VERSION=v3.4.3`, and the
  selected preset's `GGML_CUDA_PTQ1_J128`, `GGML_CUDA_GDN_L8P`,
  `GGML_CUDA_FWHT_MMQ`, `GGML_CUDA_FWHT_MMQ_GLU`, `GGML_CUDA_ARN_PRE`, and
  `LLAMA_MTP_PREFILL_LEAN` settings. Record Metal's `GGML_METAL_PQ2_COEF`,
  `LLAMA_MTP_PREFILL_LEAN`, and `GGML_METAL_SSM_CONV_ROWS` settings.
- Fixed prompt suites covering ordinary text, extended thinking, native tool
  calls, and multi-turn conversations.
- Reference logits for selected prompts and positions where the runtime can
  expose them, deterministic token sequences, MTP acceptance counts, and
  prefill/decode timings with MTP off and on. Every default MTP-on reference run
  must show nonzero offered and accepted drafts; zero acceptance invalidates
  that run as an oracle and blocks tolerances derived from it.
- A `packing_comparison` record comparing Q2_0 with PQ2_0 and PTQ1_0 on the
  same prompts and positions: selected-logit deltas, temperature-zero token
  deltas, the expected transform/grouping/backend variation, and an explicit
  packing-equivalence conclusion. Numerical tolerances must be derived only
  after this record distinguishes expected variation from implementation
  defects.

The Qwen DFlash/Bonsai acceptance experiment suggested by issue #46 is optional
research and is not a gate for this design. Its result does not replace the
built-in MTP work.

### 5.2 Stage 1: Bonsai graph correctness through Q2_0

Extend the dense qwen35 model path without changing existing Qwen behavior:

1. Accept the verified Bonsai Q2_0 tensor types and layouts, with explicit
   refusals for unsupported shapes and higher-precision exceptions not yet
   implemented.
2. Add backend-neutral graph plumbing for matrix-specific Hadamard and sign
   transforms. Keep activation-basis changes local to the required matmuls;
   do not rotate the residual stream globally unless the reference graph proves
   that is required.
3. Implement Metal and CUDA FWHT/sign operations with shape, stride, overflow,
   and unsupported-layout checks.
4. Extend the double-precision tiny-graph oracle from qwen35 patch `0013` to
   cover the Bonsai transforms. Use independent transform arithmetic and show
   that fault injections make the oracle fail.
5. Compare Q2_0 model behavior against stock llama.cpp using the Stage 0
   prompts and predetermined tolerances.

Q2_0 support here is a correctness scaffold. Later stages must not use it as a
fallback when PQ2_0 or PTQ1_0 fails.

### 5.3 Stage 2: demo-default packings with inert MTP heads

Implement the custom weight formats independently of the graph work:

- PQ2_0 decoding and matrix products on Metal.
- PTQ1_0 decoding and matrix products on CUDA.
- All dispatch ranges used by serial decode, prompt batches, and later target
  verification. A kernel that is correct only for one-token decode is
  incomplete.
- Explicit handling of embeddings, output heads, norms, MTP tensors, and other
  higher-precision weights from the inventory.

Each format gets an independent CPU reference decoder and product tests over
valid and invalid row sizes, short buffers, representative batch widths, and
backend dispatch boundaries. Tests must decode stored bytes with their own
arithmetic. Reuse PrismML's pinned implementation as a second reference, not as
a substitute for an independent oracle.

At this gate, Satyrn loads the exact default `-mtp` files with MTP disabled.
The extra head may remain inert, as in the reference runtime. Ordinary live
text and tool-call acceptance must pass on both backends before MTP is enabled.

### 5.4 Stage 3: built-in MTP and agent integration

Implement the checkpoint's own draft mechanism rather than adapting the Qwen
DFlash sidecar:

1. Load and validate the single NextN/MTP block, projection and normalization
   tensors, optional embedding/head overrides, and draft vocabulary mapping.
2. Implement the draft graph and its state/cache lifecycle, including prompt
   processing and chained drafts.
3. Implement target multi-row verification and commit semantics on Metal and
   CUDA. Existing Metal DFlash verify code may be reused only where its
   contract matches; it must not dictate Bonsai semantics.
4. Preserve session payload/snapshot correctness for target and MTP state, or
   explicitly reject unsupported snapshot operations before state is corrupted.
   Silent state loss is not acceptable.
5. At temperature zero, fixed prompts produce token-identical output with MTP
   off and on in the same ds4 build. Record draft and acceptance counters and
   verify that drafting actually engaged.
6. Measure prefill and decode separately on both backends. AUTO follows the
   requested demo-default behavior even if Satyrn's measured gain differs from
   PrismML's published gain; performance shortfalls are reported, not hidden by
   changing the default silently.
7. Satyrn installs a dedicated MTP `DecodeStep` through ds4-py's
   `set_decode_step`. It publishes accepted and replacement tokens through
   `DecodeContext`, including sampling hooks, stop handling, tentative parser
   state, cancellation, RNG restoration, native-error poisoning, and
   commit/discard behavior. A resolved MTP-on session must not
   fall back to `PlainStep` after merely configuring native counters.

The initial draft policy uses the demo's settings:

| Backend | AUTO | Draft maximum | Draft minimum probability |
| --- | --- | ---: | ---: |
| Metal | on for a valid MTP checkpoint | 1 | 0.6 |
| CUDA | on for a valid MTP checkpoint | 3 | 0.1 |

The CUDA default selects the demo's `cuda-datacenter-and-blackwell` profile.
The separate `cuda-consumer-rtx4090` profile uses draft maximum `3` and p-min
`0`. The initial consumer/Ampere `sm_86` gate must explicitly select `p_min=0`
and record that profile in the validation report rather than presenting the
datacenter/Blackwell default as the consumer profile.

`OFF` disables drafting while retaining support for the MTP checkpoint. `ON`
requires a compatible built-in head and fails clearly if it is absent or
unsupported. `AUTO` disables drafting cleanly for a plain checkpoint without a
compatible head. Invalid combinations fail at open/session construction rather
than partway through generation.

### 5.5 Public Satyrn configuration

Keep existing `dflash`, `drafter_path`, `draft_tokens`, `/dflash`, and footer
behavior for Qwen unchanged. Do not relabel DFlash as MTP. DFlash and MTP
capability bindings have separate missing-binding sets: an older Qwen library
without MTP symbols must still resolve DFlash normally.

Add a separate MTP configuration surface:

- `mtp = auto|on|off`, default `auto`.
- `builtin_mtp_draft_tokens`: zero selects the backend default; a positive value
  is an explicit cap. The name is distinct from ds4-py's DFlash
  `mtp_draft_tokens` argument.
- `mtp_p_min`: unset selects the backend default; otherwise a finite value in
  `[0, 1]`.
- CLI `--mtp auto|on|off`, `--builtin-mtp-draft-tokens N`, and `--mtp-p-min FLOAT`.
- Project configuration under `[tool.satyrn]` with the same names, plus JSON
  schema support and generated DTO updates.
- `/mtp` query/update controls and a footer showing requested/resolved MTP mode
  and committed acceptance, analogous to `/dflash` without sharing its counters.
- `/new` and `/switch` restore startup MTP settings; fork retains them, matching
  existing session-control semantics.

Add `prefill_numerics = compensated|rounded`, default unset (`null`). It is
Metal/Bonsai only, has no CLI flag, and is process-wide: a value selects
Bonsai TensorOps prefill numerics through the native setter, while `null`
resets any process-wide override to the `DS4_BONSAI25_MPP_ROUNDED` environment
default (tolerating libraries without the setter or non-Metal backends). A
non-null value on a library without the setter or an unsupported model/backend
raises `ConfigurationError`.

Add `reasoning_effort = xhigh|medium`, default unset, with project configuration,
JSON schema, generated DTOs, and CLI `--reasoning-effort`. An explicit value maps
to ds4-py's existing `ThinkMode.HIGH` for `xhigh` and `ThinkMode.MEDIUM` for
`medium`; `low` and other values are rejected. When effort is unset, an explicit
`think` wins for both model families; Bonsai defaults to `xhigh` only when
neither `reasoning_effort` nor `think` is set. Thus Bonsai `ThinkMode.NONE` with
unset effort remains valid, and existing Qwen and programmatic `think` behavior
is preserved. An explicit effort plus a conflicting non-default `think` argument
is an error, and `ThinkMode.NONE` cannot be combined with a reasoning effort. A native
`ds4_engine_has_reasoning_effort` capability binding distinguishes a template
that supports the variable from the valid `medium`-renders-no-extra-text case.
Satyrn rejects an explicit effort when that capability is absent; an unset field
and existing programmatic Qwen `ThinkMode.MEDIUM` behavior do not require the new
binding. Bonsai model validation requires template support. Reasoning effort
is fixed for a session: `/new` and `/switch` use startup settings, fork retains
them, and mid-generation changes are rejected.

The native loader exposes its existing family-plus-variant identity, including
a distinct `DS4_VARIANT_BONSAI25`, derived from the Stage 0 fingerprint rather
than `general.architecture` or MTP-head presence alone. Bonsai requires the
complete inventoried transform/sign-tensor fingerprint; Qwen does not have it.
An unknown or ambiguous fingerprint is an error. Head presence is a separate
capability.

For Bonsai, including a plain checkpoint without an MTP head, `dflash=on` or a
DFlash sidecar path is unsupported and produces a clear model-specific error.
For Qwen, including a Qwen checkpoint with an MTP block, `mtp=on` remains
unsupported; `auto` does not change existing behavior. Enabling both explicit
draft implementations is invalid. The builder may introduce a small internal
decode-policy abstraction to keep these rules out of CLI and session code, but
must not redesign the existing public DFlash API as part of this project.

Native `ds4_engine_sampling_defaults` owns Bonsai's thinking-mode sampling
defaults: temperature `1.0`, top-p `0.95`, top-k `20`, and min-p `0`. Explicit
Satyrn sampling overrides still win. Initial non-thinking support does not infer
a partial model-card profile: Bonsai `ThinkMode.NONE` requires explicit
temperature, top-p, top-k, and min-p values at construction and otherwise fails
clearly. This avoids silently applying thinking defaults; no presence-penalty
control or automatic non-thinking profile is added in this project. Existing
think-budget controls remain model-independent and receive Bonsai-specific live
tests rather than a separate implementation.

### 5.6 Patch and documentation layout

- Add Bonsai commits to `patches/qwen35/` and export them through `ds4-export`.
- Extend the existing qwen35 design ledger with the new patch inventory,
  provenance, and adoption status.
- Add focused native tests beside the existing qwen35 Metal/CUDA tests and
  model-free agent tests beside the current configuration/session scenarios.
- Add Bonsai entries to the model corpus only after Stage 0 pins their exact
  identities.
- Document the supported artifacts, backend defaults, limitations, environment
  variables, download commands, and acceptance commands in `README.md` and
  `tests/e2e/README.md` when the corresponding stage becomes usable.
- Record reference and live results in a new
  `docs/reports/bonsai-2-5-27b-validation.md`, separating vendor claims from
  Satyrn measurements.

## 6. Verification and release gates

### Every stage

Run a focused failing test before each runtime behavior change, then the
smallest implementation that passes it. Run the relevant native or Python
module tests and finish with:

```bash
uv run --frozen prek run --all-files --show-diff-on-failure
bash tests/ds4_tools_test.sh
uv run --frozen pytest tests/e2e/model_free \
  --cov=satyrn_agent --cov-branch --cov-report=term-missing \
  --cov-fail-under=100
ds4-check --model qwen35
```

For workflow changes, also run `actionlint` on the affected workflows. Build
checks use `ds4-check --build` with the explicit backend; ambient `nvcc` never
selects CUDA. Documentation-only edits use direct static verification and do
not gain tests that merely assert documentation text.

### Native correctness gates

- FWHT, sign flips, PQ2_0, and PTQ1_0 pass independent CPU-oracle tests.
- The tiny Bonsai graph matches a double-precision reference, and documented
  fault injections fail the relevant checks.
- Invalid types, shapes, strides, and buffers fail before a kernel launch or
  state mutation.
- For every supported artifact, the loader-reported context limit equals the
  GGUF `context_length` recorded in Stage 0; any lower clamp fails the gate.
- Q2_0 agrees with stock llama.cpp within the prerecorded Stage 0 tolerances.
- Default packings agree with their references and do not silently fall back to
  another artifact or backend.
- Existing qwen35 Metal and CUDA numerical suites still pass.

### Live Metal gate

On a recorded Apple Silicon machine:

1. Build the reconstructed qwen35 series with the explicit Metal backend.
2. Run the pinned PQ2_0 MTP checkpoint with MTP off through text, extended
   thinking, tool-call, and multi-turn prompts.
3. Repeat with MTP on; require deterministic off/on token equality at
   temperature zero and nonzero draft engagement.
4. Instrument Bonsai target verification and prove multi-row dispatch on Metal
   rather than serial-only verification. Cover the default one-draft/two-row
   case and every wider verification batch the implementation supports.
5. Run Satyrn Agent acceptance, including sampling overrides, think-budget
   closing, `/mtp`, `/new`, `/switch`, and fork.
6. Exercise the selected snapshot/payload contract, including restore and fork
   where supported. For supported operations, round-trip target and MTP state
   and require subsequent generation to match an uninterrupted control. For
   unsupported operations, require a clear error before any state mutation and
   continued generation that matches an untouched control.
7. Run the existing pinned Qwen live suite to prove no Metal regression.
8. Record timings, memory, acceptance, failures, and exact commands.

### Live CUDA gate

On a recorded NVIDIA machine:

1. Reconstruct and build with `--backend cuda` and the recorded architecture.
2. Run focused PQ2_0-independent and PTQ1_0 CUDA tests, the Bonsai graph oracle,
   and multi-row verify tests. Run compute-sanitizer memcheck on the new CUDA
   suites where available; unexpected errors block adoption.
3. Run the pinned PTQ1_0 MTP checkpoint through the same MTP-off/on and agent
   acceptance matrix as Metal.
4. Prove multi-token target verification engages on CUDA rather than falling
   back to serial-only or a different implementation.
5. Run the consumer/Ampere `3/0` profile live on `sm_86`. Keep a separate
   configuration test proving that unmodified CUDA AUTO resolves the
   datacenter/Blackwell `3/0.1` default; do not present that default as the
   consumer profile.
6. Run the existing Qwen CUDA suites and a live Qwen regression prompt set.
7. Record timings, memory, acceptance, failures, and exact commands.

Portable CI remains model-free. Missing live hardware may leave a stage carried
but unadopted, with that status explicit in the ledger; it does not justify a
claim of full Bonsai support.

## 7. Builder discretion

The builder may decide:

- Exact source-file and test-file decomposition within the qwen35 patch series.
- Whether transforms and quantized products are fused or separate, provided the
  independent oracles exercise every production dispatch path.
- Internal native interfaces and a small internal policy abstraction for
  DFlash versus MTP.
- Exact numerical tolerances from Stage 0 reference measurements, with the
  derivation recorded before implementation results are accepted.
- Commit boundaries and whether to land stages separately.
- Additional shape, sanitizer, and regression cases beyond the required matrix.

The builder must not change the selected artifacts, native-runtime decision,
MTP defaults, public compatibility rules, or live-gate requirements without a
design revision.

## 8. Completion

This project is complete when the exact default checkpoints run natively in
Satyrn Agent on Metal and CUDA, MTP AUTO engages with the stated defaults,
ordinary and speculative deterministic decoding agree, existing Qwen behavior
passes its regressions, all portable gates pass, and both backends' live results
are published in the validation report. Vision and the other excluded follow-ups
are not needed for that claim, but the exclusions must remain visible in the
user documentation.
