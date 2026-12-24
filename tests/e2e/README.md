# Satyrn E2E tests

## Model-free public-flow scenarios

`tests/e2e/model_free` is the primary suite. JSON scenarios in
`tests/e2e/scenarios/` drive public `satyrn_agent.open()` through real ds4-py
workers and sessions. Only the external native library is replaced by ds4-py's
deterministic `FakeNative` and scripted optional DFlash bindings. The
`capability-think-budget_forced` scenario proves the exact forced closing
sequence. `test_think_budget.py` covers staged-token rewinds, reopened think
blocks, reply reset, and immediate close. Harness tests cover successful and
failed writes, non-success tool outcomes, shell-result exclusion, and run reset.

`tests/e2e/schema/scenario.schema.json` is the external contract. Generate
TypedDicts with `uv run --frozen datamodel-codegen` after schema edits. The
project uses `practical-py314-20261104`; use `--recommend-options` for
schema-specific review. `jsonschema` performs runtime validation, followed by
explicit conversion of JSON arrays to sets. No Pydantic models or TypeAdapter
are used.

Run the independent coverage gate:

```bash
devenv shell -- uv run --frozen pytest tests/e2e/model_free \
  --cov=satyrn_agent --cov-branch --cov-report=term-missing \
  --cov-fail-under=100
```

Auxiliary unit tests are limited to parameterized values and complex
exception/external-service doubles. They are not used to fill missing E2E
branches. Model-free coverage is not native inference or live parity evidence.

## Real patched-engine acceptance tests

The tests in `tests/e2e/live` use the actual installed `satyrn_agent`, the pinned
ds4-py companion, a patched `libds4`, and real target/drafter GGUFs. They do not
use `FakeNative` or scripted decode steps. Every round uses the shared
token/transcript/native-position alignment assertion in `tests/conftest.py`.

`test_harness_tui.py` uses the same real library and models through the
installed `SatyrnAgentExtension`, ds4-py `DS4Model`, `AgentRuntime`, and TUI.
It requires an initial DFlash footer, offered and accepted drafts, multiple
user turns, a real `read_file` call/result, think-budget changes, off/on metric
behavior, save/new/switch, and supported compaction. The live think-capability
tests also compare soft and forced closing. The live first-write case records
thinking before and after a real write, then checks the next user run. Each generation prompt
checks committed token IDs against assistant segments and native position;
DFlash spans also reconcile token count with committed blocks plus accepted
drafts. A supplied live environment must not skip a required branch.

## Required identity and library inputs

See [Models](../../README.md#models) for the pinned model sources, download
commands, and SHA-256 checks.

```bash
export SATYRN_TEST_MODEL=/path/to/dense-qwen35.gguf
export SATYRN_TEST_DRAFTER=/path/to/matching-dflash.gguf
export SATYRN_TEST_LIB=/path/to/patched/libds4.dylib
```

For the build/check workflow, also set:

```bash
export SATYRN_TEST_DS4_SRC=/path/to/patched/ds4
```

`tests/e2e/corpus.json` pins prompts, seeds, expected native sampling defaults,
and model/drafter SHA-256 and quantization values. The current values are proposed
identities and require PR review approval. An external hash environment variable
cannot substitute for this repository identity check.

The corpus also maps each case to normal decode branches and expected terminal
reasons. Tests load it through typed validators and fail with corpus-adjustment
diagnostics when a required branch is not reached. Do not replace that branch
with a mock, a coverage exclusion, or a post-round skip.

### Bonsai 2.5 Metal MTP fixture

The Metal product is `Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf`, pinned by the
Bonsai corpus SHA-256. `BONSAI25_CONTEXT` is an optional positive integer and
defaults to 100000; the recorded Mac Studio Satyrn fixture and Mac mini
llama.cpp reference runs use 8192. Set
`BONSAI25_BACKEND=metal`, `BONSAI25_MODEL` and `SATYRN_TEST_LIB` to the patched
Metal library. Run from the matching native source directory so the Metal
shader files resolve, and use `uv run --project` for the outer Python project:

```bash
export REPO=/path/to/satyrn-agent
export BONSAI25_BACKEND=metal
export BONSAI25_MODEL=/path/to/Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf
export BONSAI25_CONTEXT=8192
export SATYRN_TEST_LIB="$REPO/.ds4/live-metal/libds4.dylib"
cd "$REPO/.ds4/tree"
uv run --frozen --project "$REPO" pytest \
  "$REPO/tests/e2e/live/test_bonsai25_mtp.py" -q
```

The dedicated fixture never uses `SATYRN_TEST_MODEL` or `SATYRN_TEST_DRAFTER`.
It covers ordinary text, xhigh/medium, native tools, multi-turn, sampling and
think-budget controls, `/mtp`, `/new`, `/switch`, fork, snapshot/payload state
and atomic refusals. Native numerical and device gates are:

```bash
cd "$REPO/.ds4/tree"
make test-bonsai25-host test-bonsai25-metal test-bonsai25-mtp test-bonsai25-mtp-metal test-bonsai25-live
BONSAI25_MTP_MODEL="$BONSAI25_MODEL" ./tests/test_bonsai25_mtp_metal
BONSAI25_MODEL="$BONSAI25_MODEL" BONSAI25_MTP_MODE=auto \
  BONSAI25_REFERENCE="$REPO/tests/e2e/bonsai25/reference.json" \
  ./tests/test_bonsai25_live
```

Run the binaries from the native directory when not using `make -C`. The live
harness uses the resolved Metal default `1/0.6`, requires accepted drafts and
two-row verification, and rejects the PTQ1_0 CUDA artifact on Metal.

Repeated sessions must not grow process memory when the caller has no
autorelease pool, as with a plain C program or a ds4-py worker thread. This
check creates, syncs, evaluates, runs one built-in MTP round and frees
sessions on the main thread and on a worker thread. It fails if the physical
footprint grows by more than 128 MiB over three cycles after a warm-up cycle:

```bash
DS4_TEST_MODEL="$BONSAI25_MODEL" make test-metal-session-leak
```

### Bonsai PQ2_0 TensorOps parity on Apple M5

Build the native tools and shared library with Xcode and a macOS SDK that
provides Metal 4. The runtime log must report `tensor_matmul=on`. Set these
environment switches before loading the model to enable compensated TensorOps:

- `DS4_BONSAI25_FFN_MPP=1`: feed-forward gate, up and down projections;
- `DS4_BONSAI25_QKV_MPP=1`: fused QKV projection;
- `DS4_BONSAI25_RECURRENT_MPP=1`: recurrent gate and output projections;
- `DS4_BONSAI25_FULL_ATTN_MPP=1`: full-attention Q/K/V/output projections;
- `DS4_BONSAI25_FFN_MPP_REUSE=1`: share the FFN gate/up residual pre-pass on
  unsplit products (also needs `DS4_BONSAI25_FFN_MPP=1`); a split product
  recomputes the residual for each part;
- `DS4_BONSAI25_MPP_TAILS=1`: admit token counts not divisible by 32 and split
  unaligned products above 128 tokens into a 128-token-tile head and a 32-token
  remainder (or the decode coefficient kernels for remainders of eight rows or
  fewer); `DS4_BONSAI25_MPP_TAIL_SPLIT_OFF=1` keeps the single bounded tile.

Without `DS4_BONSAI25_MPP_TAILS=1`, a TensorOps product requires at least 32
tokens, a token count divisible by 32, and output rows divisible by 64. At load
time, the engine checks that each eligible weight tensor for an enabled route
fits binary16 after dequantization. Wider weights use the FP32 path.

Set `DS4_TEST_BONSAI25_MPP=1` when running `test-bonsai25-metal` to check both
tensor tile sizes against the same double-precision oracle. With
`BONSAI25_MODEL` set to the pinned Metal fixture, run
`make test-bonsai25-mpp-routes-metal` from the native tree to check the
FFN/FFN-reuse/QKV/recurrent/full-attention route scripts with inherited
switches cleared. With `BONSAI25_REFERENCE` also set,
`make test-bonsai25-verify2-route-metal` checks the verify2 kernel routing
(`test-bonsai25-routes-metal` runs both targets). For the pinned live corpus,
set `DS4_QWEN4_PREFILL_CHUNK=32` so each prompt includes an aligned batch. Run
`test_bonsai25_live` with `BONSAI25_MTP_MODE=off` and again with
`BONSAI25_MTP_MODE=auto`.

#### Opt-in rounded TensorOps numerics

The default TensorOps product is compensated: each K tile runs two products,
one on the activations and one on the residual that the tensor unit drops.
`DS4_BONSAI25_MPP_ROUNDED=1`, or the native setter
`ds4_engine_set_bonsai25_mpp_rounded`, selects a rounded mode instead. It
rounds each activation once to the nearest value with 10 mantissa bits and runs
one product per tile. The mode is opt-in and off by default. Whether its
tolerance is acceptable has not been decided; that decision is pending human
review.

The rounded mode meets the existing `3e-4` oracle bound on the random-input
product cases. On the sparse cancellation case, the error of any one-product
kernel can reach `2^-11` (4.88e-4 at scale 1). The oracle therefore checks that
case against `5e-4` in rounded mode only. The compensated default keeps `3e-4`
everywhere. Run the oracle in both modes:

```bash
DS4_TEST_BONSAI25_MPP=1 DS4_TEST_BONSAI25_MPP_TAILS=1 DS4_BONSAI25_MPP_TAILS=1 \
  ./tests/test_bonsai25_metal
DS4_BONSAI25_MPP_ROUNDED=1 DS4_TEST_BONSAI25_MPP=1 DS4_TEST_BONSAI25_MPP_TAILS=1 \
  DS4_BONSAI25_MPP_TAILS=1 ./tests/test_bonsai25_metal
```

`test_bonsai25_live` prints the TensorOps launch counters for each mode, so a
run shows which kernel actually ran. On the pinned live corpus, with every
opt-in route enabled, the rounded mode passes with no token mismatches. Its
worst absolute log-prob delta is 0.002826, and MTP auto still accepts 53 of 59
drafts.

A wider comparison measured the drift against the compensated default with
teacher forcing: 96 prompts, 9,792 decode steps and 289,225 prompt tokens. One
argmax changed, at a reference margin of 0.0002. The median of the per-prompt
worst log-prob deltas was 0.009 and the maximum was 0.24. Median prefill was
about 1.96x faster.

In satyrn-agent, the `prefill_numerics` config field selects the mode:
`"rounded"` or `"compensated"`. `null`, the default, resets any process-wide
override to the native default and leaves the environment variable in charge
(it tolerates a library without the setter or a non-Metal backend). The engine
applies the setting on its worker before the first prefill. Opening the engine
raises `ConfigurationError` if a non-null value needs a setter the loaded
`libds4` lacks or the model is not Bonsai 2.5 on Metal.

### Bonsai PQ2_0 Metal decode and transform kernels

Patch `0102` routes single-token PQ2_0 products to a dedicated kernel that
computes four weight rows per SIMD group from one shared activation-coefficient
vector. `DS4_BONSAI25_PQ2_SINGLE_OFF=1` returns to the generic coefficient
kernel, and `DS4_BONSAI25_PQ2_SINGLE_ROWS=1` selects the one-row variant. The
engine reads both variables once. The Metal oracle checks every variant against
the reference and requires the four-row result to equal the one-row result bit
for bit.

The four-row and one-row kernels give identical live output. Against the
generic kernel they give the same tokens and drafts, but log-probs differ by
about 1e-6 to 1e-5. The pinned live corpus passes unchanged, with MTP off and
auto: 0 token mismatches, 53 of 59 drafts, worst absolute log-prob delta
0.003175 (0.003176 before). With `DS4_BONSAI25_PQ2_SINGLE_OFF=1` the corpus
reproduces the previous output exactly. MTP-off decode of 160 tokens from a
512-token prompt measured about 41.3 to 41.9 tok/s, against 11.6 tok/s with the
switch off.

Patch `0103` runs 1024-wide Hadamard transform blocks on a register and
shuffle kernel by default. `DS4_BONSAI25_XFORM_FAST_OFF=1`, read once, keeps
the generic kernel. The Metal oracle compares the two kernels byte for byte on
forward, grouped-permutation and in-place inverse transforms. The live corpus
output is identical with and without the patch. Paired compensated prefill was
3.0% to 4.3% faster at the median for 255 to 4096 tokens, with byte-identical
final logits.

Patch `0104` routes two-token PQ2_0 verify, the built-in MTP shape, to the
four-row-per-SIMD-group kernel by default. `DS4_BONSAI25_VERIFY2_ROWS=0`
restores the generic coefficient kernel and `=2` selects two rows per SIMD
group; the environment is read once. The verify kernels are not bit-identical
to the generic kernel. The live corpus keeps the same output with MTP off and
auto (0 token mismatches, 53 of 59 drafts, worst absolute and relative deltas
0.003114 and 0.004030), and a paired 160-token decode from a 512-token prompt
on the M5 Max measured median 46.60 tok/s with MTP auto against 42.04 tok/s
with MTP off and 17.41 tok/s with `VERIFY2_ROWS=0`; tokens matched in every
arm.

Patch `0105` splits an unaligned TensorOps prefill product above 128 tokens,
with `DS4_BONSAI25_MPP_TAILS=1`, into an aligned 128-token-tile head and a
32-token-tile remainder, or on the decode coefficient kernels for remainders
of eight rows or fewer. `DS4_BONSAI25_MPP_TAIL_SPLIT_OFF=1` keeps the single
product; the environment is read once. With every TensorOps route and tails
enabled, the live corpus splits 400 products per run and its output is field
for field identical to the unsplit run with MTP off and auto, in compensated
and rounded modes (worst deltas 0.003175/0.003992 and 0.002830/0.003889, zero
mismatches, 53 of 59 drafts). Paired M5 Max prefill medians: 129 tokens
526.3 -> 377.5 ms compensated and 320.1 -> 249.0 ms rounded; 257 tokens
672.3 -> 590.1 ms and 408.8 -> 373.1 ms; 513 tokens 1248.6 -> 1136.8 ms and
740.4 -> 702.0 ms. The split is not bit-identical for remainders of eight rows
or fewer; for remainders above eight rows the oracle now checks split and
unsplit outputs byte for byte (`0106`).

Patch `0107` removes the dead bounded template parameter and duplicate
pipeline names from the compensated TensorOps kernel, and reduces the launch
statistics to `[rounded][n128]`. Patch `0108` makes all six route scripts clear
inherited Metal switches, replaces the undefined decode-harness interface in
the verify2 route script with the pinned live harness, and adds the route
Makefile targets. Patch `0110` caches the route environment switches once per
process and drops the unreachable verify-row clause from the full-attention
route gates. Patch `0111` prints a load-time line naming any eligible weight
range refused by the binary16 fit check and replaces the hand-written route
suffix checks with one static table.

### Bonsai 2.5 CUDA MTP fixture

`test_bonsai25_mtp.py` is the dedicated CUDA live fixture. It requires:

```bash
export BONSAI25_BACKEND=cuda
export BONSAI25_MODEL=/path/to/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf
export SATYRN_TEST_LIB=/path/to/patched/libds4.so
export BONSAI25_MTP_P_MIN=0
tools/ds4-cuda.sh uv run --frozen pytest tests/e2e/live/test_bonsai25_mtp.py -q
```

The fixture hash-checks the PTQ1_0 artifact against the Bonsai corpus, asserts
the opened backend and `sm_86` device identity, and requires explicit consumer
`3/0` (or the test's stated AUTO control). It does not use the Qwen
`SATYRN_TEST_MODEL` or `SATYRN_TEST_DRAFTER` variables and never skips a branch
because they are absent. The Python file covers ordinary text, xhigh and medium
reasoning effort, native tools, multi-turn, `/mtp`, `/new`, `/switch`, and fork.
The native `test_bonsai25_mtp_cuda` harness covers supported-state round-trips
and atomic open-verify refusals with unchanged continued generation.

The native state/error acceptance gate is:

```bash
BONSAI25_MTP_MODEL="$BONSAI25_MODEL" \
  tools/ds4-cuda.sh env CUDA_ARCH=sm_86 \
  .ds4/tree/tests/test_bonsai25_mtp_cuda
```

The native reference-parity gate uses the same approved model and the checked-in
reference contract:

```bash
BONSAI25_MODEL="$BONSAI25_MODEL" \
BONSAI25_REFERENCE=tests/e2e/bonsai25/reference.json \
BONSAI25_BACKEND=cuda \
BONSAI25_MTP_MODE=auto \
BONSAI25_MTP_DRAFT_TOKENS=3 \
BONSAI25_MTP_P_MIN=0 \
  tools/ds4-cuda.sh env CUDA_ARCH=sm_86 \
  .ds4/tree/tests/test_bonsai25_live
```

The CUDA sanitizer profile is:

```bash
BONSAI25_MTP_MODEL="$BONSAI25_MODEL" BONSAI25_MTP_SANITIZER=1 \
  tools/ds4-cuda.sh compute-sanitizer --tool memcheck --leak-check=no \
  .ds4/tree/tests/test_bonsai25_mtp_cuda
```

`test_bonsai25_live` identifies the artifact by SHA-256, which costs about 19 s
for the 6.2 GB Bonsai file. `BONSAI25_HASH_CACHE=<scratch path>` memoizes that
hash for development sweeps, and enabling it is a contract: the caller declares
that the artifact at `BONSAI25_MODEL` will not change while the entry is reused.
A rebuilt, requantized or replaced artifact needs a new sidecar path, or a
deleted one, because a reused entry reports the hash it was written with. Use
one private scratch path per artifact.

The entry also records the inode, size and nanosecond mtime and ctime, so an
accidental in-place rewrite misses the cache; those stamps guard against reuse
by mistake, they are not evidence of content. A hash is accepted, and written,
only when the file's identity was unchanged across the read, and a run whose
artifact keeps changing while it is hashed refuses to report an identity.

`ctx=100000` with host-mapped `5.80 GiB` weights plans `6.11 GiB` KV plus
`1.09 GiB` buffers, so the 12 GiB RTX 3060 gate needs about `8.4 GiB` free.
Close other GPU consumers. The separate Task 11 Qwen regression used the
approved `Qwen3.8-27B-Q4_K_M.gguf` target, omitted the drafter, disabled DFlash
and ran serial `PlainStep` at `ctx=100000`. Its final evidence is
`evidence/task11-qwen-rtx3090-serial-prompt-set.log`. The dedicated Bonsai
fixture does not execute or claim Qwen DFlash support.

## Run

```bash
devenv shell -- uv run --frozen pytest tests/abnormal tests/e2e/live
```

The real acceptance gate requires this real-engine run. The model-free 100%
coverage result does not replace it. Tests skip with an explicit missing-input
message when the required environment or approved identity is absent.

The parity test saves one real DFlash-mode snapshot, runs serial `PlainStep`, then
restores native/transcript/RNG state and runs `DFlashStep`. It compares token IDs,
stop reasons, RNG continuation, and event types in that same verify mode. It does
not compare DFlash-mode numerics with ordinary decode mode.

Timing is measured externally and recorded with platform, model, and drafter
metadata. There is no wall-time regression assertion.

## Add a model-free scenario

1. Add a JSON file in `tests/e2e/scenarios/` with `version`, `id`, `backend`,
   `native`, `config`, `rounds`, and `expected_branches`.
2. Put native inputs and expected observations in the scenario. Do not add
   scenario-specific values to the shared runner.
3. Use `expected_branches` to require real behavior. Do not use native call names
   as substitutes for that behavior.
4. If you change `tests/e2e/schema/scenario.schema.json`, regenerate both named
   jobs:

   ```bash
   devenv shell -- uv run --frozen datamodel-codegen --all-jobs
   ```

5. Run the new scenario by ID, then run the full coverage gate:

   ```bash
   devenv shell -- uv run --frozen pytest \
     'tests/e2e/model_free/test_scenarios.py::test_model_free_scenario[<scenario-id>]' \
     -q
   ```

The prek checks validate scenario documents, generated types, and generated-model
drift. The 100% line and branch gate must also pass.

## Add a live corpus case

1. Add a case to `tests/e2e/corpus.json` with `name`, `prompt`, `seed`,
   `temperature`, `max_tokens`, and `branches`.
2. Add optional values only when the case needs them: `ctx`, `draft_tokens`,
   `think`, `think_budget`, `stop_sequence`, and `expected_reason`.
3. Map branches to observable behavior. Do not map an early return with no draft
   request to a native empty-draft return.
4. If the case checks metrics, add its name to the parameter list in
   `tests/e2e/live/test_metrics.py` and add `tests/e2e/live/expected/<case>.json`.
   The file must contain all five nonnegative integer counters:
   `committed_blocks`, `drafts_offered`, `drafts_accepted`,
   `replacement_anchors`, and `discarded_tails`.
5. Set the required model, drafter, library, and source variables. Hold
   `/Users/koudai/work/.dflash-locks/gpu` with your local lock tool, then run the
   focused test and the full live suite.

`assert_metrics()` validates the metric snapshot before comparison. Use
`assert_output()` for other text files or JSON mappings. A JSON mapping requires
a `.json` path.

## Update inline-snapshot files

Inline-snapshot files live in `tests/e2e/live/expected`. The default configuration
disables snapshot updates. CI also disables updates. Update snapshots only when
you intend to change expected behavior.

1. Review each proposed change interactively. If you use the live suite, set the
   required environment variables and hold the GPU lock first:

   ```bash
   devenv shell -- uv run --frozen pytest tests/e2e/live/test_metrics.py \
     --inline-snapshot=review
   ```

2. Apply only the changes that you reviewed:

   ```bash
   devenv shell -- uv run --frozen pytest tests/e2e/live/test_metrics.py \
     --inline-snapshot=fix
   ```

3. Inspect `git diff` and run the complete checks, including the live suite and
   `git diff --check`.

Do not use `create` or `fix` to accept a regression without reviewing it. New
snapshots still need schema, type, and branch checks. Metric snapshots do not
need a datamodel-code-generator job.


### Bonsai 2 9B Metal/CUDA fixture

`test_bonsai2_9b.py` is the environment-gated Bonsai 2 9B Metal and CUDA live
matrix. It requires:

```bash
export BONSAI2_9B_BACKEND=metal   # or cuda
export BONSAI2_9B_MODEL=/path/to/Ternary-Bonsai-2-9B-PQ2_0.gguf  # or -PTQ1_0.gguf on CUDA
export SATYRN_TEST_LIB=/path/to/patched/libds4.so # or .dylib on Metal
export BONSAI2_9B_CONTEXT=20480
devenv shell -- uv run --frozen pytest tests/e2e/live/test_bonsai2_9b.py -q
```

The fixture selects the target from `tests/e2e/bonsai2_9b/corpus.json` for
the requested backend and hash-checks the artifact.

The fixture hash-checks the pinned PQ2_0 (Metal) or PTQ1_0 (CUDA) artifact
against `tests/e2e/bonsai2_9b/corpus.json`, asserts the Bonsai 2 9B variant 10
identity and `PlainStep`, checks the thinking/non-thinking sampling profiles,
prompt, tool, multi-turn, sampling-override, think-budget, payload/fork, and
MTP/DFlash refusal paths, and compares deterministic tokens with the captured
`tests/e2e/bonsai2_9b/reference.json` contract. The source-only `Bonsai 2 9B`
scope excludes MTP, DFlash, vision, Q2_0 runtime support, KV quantization,
Metal PTQ1_0, and CUDA PQ2_0. The 20K-context memory target is 3.1 GB (3.5 GB accepted with an
explicit recorded exception), measured as the unified budget of model, KV,
and prefill/scratch buffers. With the 256-token 9B prefill workspace the
native planned budget is 3.08 GiB; process RSS and peak footprint exclude the
clean file-backed model mapping. Recorded live Metal evidence, memory
accounting, and limitations are in `docs/reports/bonsai-2-9b-validation.md`.
