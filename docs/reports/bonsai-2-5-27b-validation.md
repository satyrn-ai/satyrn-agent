# Bonsai 2.5 27B reference validation

Status: **DONE_WITH_CONCERNS.** The captureable Oracle matrix, required Metal
MTP-off/on matrix and Metal product reference are recorded with recomputable
selected values. `reference_acceptance.complete` is `false` because the
remaining CUDA, raw-logit and pinned-toolchain gates below are still blocked.

The machine-readable contract is `tests/e2e/bonsai25/reference.json`
(`format_version` 2). Every number and command in this report is taken from that
file or from the logs it cites.

## 1. Identity

| Field | Value |
| --- | --- |
| Model repository | `prism-ml/Ternary-Bonsai-2.5-27B-GGUF` |
| Revision | `28a7093cc25bc151cc2b284c5570f12ce343fdcf` |
| Stock runtime | `ggml-org/llama.cpp` `b11556` / `a9d27ac693ff0a1d3cba449c912c2b891904a4c7` |
| PrismML runtime | `PrismML-Eng/llama.cpp` `prism-b12220-41c86f7` / `41c86f7d6d0ab27c5d0529958d7ee7aa3091309f` |

| Role | File | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| Scaffold | `Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf` | 7 912 178 944 | `b0f83de8481c3200c529aef5fb495dbfedf2a4a3f017f7a3ea0a69c67be1d306` |
| Metal product | `Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf` | 7 492 338 944 | `ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23` |
| CUDA product | `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` | 6 232 818 944 | `e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431` |

All three hashes were re-checked with `sha256sum` and match the pinned values.

## 2. Chat template and request contract

The exact 8 952-character template is stored in `chat_template.text`; its
SHA-256 is `c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041`
and each inventory records the same digest. The template is verified by hash in
`is_reference`, so the contract is self-contained.

Each prompt records its input explicitly:

* `messages` and `tools` exactly as rendered;
* `reasoning_effort` (`xhigh`, `medium`, or `null` for the template default) and
  the exact `chat_template_kwargs` sent to `/apply-template`;
* `render_request` (endpoint plus complete payload);
* the rendered string and prompt token ids.

Each run records the complete `/completion` payload under `request.payload`
(prompt, `temperature=0`, `seed=1`, `n_predict=24`, `n_probs=5`,
`cache_prompt=false`, `return_tokens=true`) and the exact `server_command`.
Later tasks can reproduce the template, the render input, and every generation
request from the JSON alone.

## 3. Inventory and fingerprint

Each artifact has 866 uniquely named tensors with identical names and shapes:
402 transformed weights, a sign table with widths `[5120, 6144, 17408]`,
15 MTP-only tensors and 464 higher-precision entries. The 19-field `qwen35` context, tied-output decision
(`false`) and shared 248 320-entry draft vocabulary are recorded.

The fingerprint now commits to the sign/transform contract, not just document
shape:

* required metadata includes version, block size, transform, axis, sign mode,
  sign widths, SHA-256 of the canonical sign table, GDN-v grouping and
  tied-output;
* required tensors carry exact name, shape, dtype and forward/inverse transform
  for the embedding, output, attention and feed-forward weights;
* all 15 MTP-only tensors are required when an MTP block is present, and
  `mtp_independent` allows a Bonsai inventory without it.

`matches_bonsai_fingerprint` is exercised positively on real Bonsai inventories
with and without the MTP block, and negatively on Qwen inventories with and
without an MTP block, on a mutated sign table, and on altered required-tensor
shape/dtype. The Qwen corpus regression remains unchanged.

## 4. Required run matrix

*Historical initial capture; superseded by §19.* The current matrix has 7
captured cells, 0 partial, 1 blocked and 4 not-applicable. The Metal and Q2_0
MTP-off cells are now captured with five runs each.

The contract enumerates all 12 runtime × model × MTP cells. Missing cells are
blocked, never silently omitted; `reference_acceptance.matrix_complete` is
`false`.

| Runtime | Model | MTP | Status | Evidence / reason |
| --- | --- | --- | --- | --- |
| stock | Q2_0 | off | blocked | no stock MTP-off capture |
| stock | Q2_0 | on | captured | 5 runs |
| stock | PQ2_0 | off/on | not-applicable | stock supports Q2_0 only |
| stock | PTQ1_0 | off/on | not-applicable | stock supports Q2_0 only |
| prism | Q2_0 | off | blocked | no PrismML Q2_0 MTP-off capture |
| prism | Q2_0 | on | captured | 5 runs |
| prism | PQ2_0 | off | blocked | no Metal execution; CUDA capture is auxiliary only |
| prism | PQ2_0 | on | blocked | only server-log counters survive; no payload |
| prism | PTQ1_0 | off | blocked | no PTQ1_0 MTP-off capture |
| prism | PTQ1_0 | on | captured | 5 runs |

Counts: 3 captured, 0 partial, 5 blocked, 4 not-applicable. The PQ2_0 MTP-off
values are stored inside `packing_comparison` (`candidate_logprobs`,
`candidate_text`) so its deltas are independently recomputable even though no
`ReferenceRun` exists. That capture ran on the CUDA binary and is retained only
as auxiliary CUDA packing evidence; it is not counted as Metal coverage.

## 5. Captured runs

Fifteen MTP-on runs are stored (5 prompts × stock/Q2_0, PrismML/Q2_0,
PrismML/PTQ1_0). All have 24 token ids, first-position selected-token
log-probabilities, aligned token ids, timings and nonzero offered/accepted
drafts.

| Prompt | Runtime | Prefill tok/s | Decode tok/s | Offered | Accepted |
| --- | --- | ---: | ---: | ---: | ---: |
| ordinary | prism Q2_0 | 10.42 | 5.02 | 13 | 10 |
| ordinary | prism PTQ1_0 | 7.82 | 5.01 | 13 | 10 |
| ordinary | stock Q2_0 (CPU) | 1.18 | 0.91 | 13 | 10 |
| xhigh | prism Q2_0 | 10.47 | 5.05 | 13 | 10 |
| xhigh | prism PTQ1_0 | 7.94 | 4.97 | 13 | 10 |
| xhigh | stock Q2_0 (CPU) | 1.18 | 0.92 | 13 | 10 |
| medium | prism Q2_0 | 10.38 | 5.20 | 12 | 10 |
| medium | prism PTQ1_0 | 7.56 | 5.17 | 12 | 10 |
| medium | stock Q2_0 (CPU) | 1.17 | 0.95 | 12 | 10 |
| native-tool | prism Q2_0 | 10.52 | 5.67 | 11 | 11 |
| native-tool | prism PTQ1_0 | 7.97 | 5.59 | 11 | 11 |
| native-tool | stock Q2_0 (CPU) | 1.09 | 0.96 | 11 | 11 |
| multi-turn | prism Q2_0 | 10.61 | 5.58 | 11 | 11 |
| multi-turn | prism PTQ1_0 | 7.95 | 5.76 | 11 | 11 |
| multi-turn | stock Q2_0 (CPU) | 1.11 | 0.96 | 11 | 11 |

## 6. Selected-value semantics

`selected_logprobs` are the five **first-position selected-token
log-probabilities** from `top_logprobs`; `selected_token_ids` are the matching
candidate ids and `selected_position` is `0`. They are not raw logits.
`selected_logits` is `null` for every run and the contract keeps the
`raw-selected-logits-unavailable` gate. The server API does not expose raw
pre-softmax logits, and `llama-perplexity --save-all-logits` was not completed.
No field is labelled as a raw logit.

## 7. Comparisons (independently recomputable)

Every comparison stores the common token ids, both log-probability vectors,
both generated texts, both token-id arrays where available, and the recomputed
max/mean deltas. `is_reference` rejects a record whose stored deltas, token
mismatches or alignment do not match its source values.

Packing, Q2_0 baseline vs candidate:

| Prompt | Packing | Max abs | Mean abs | Token comparison |
| --- | --- | ---: | ---: | --- |
| ordinary | PQ2_0 | 0.044156 | 0.020957 | text equal |
| ordinary | PTQ1_0 | 0.055388 | 0.021542 | ids equal |
| xhigh | PQ2_0 | 0.051198 | 0.017937 | text equal |
| xhigh | PTQ1_0 | 0.045677 | 0.015165 | ids equal |
| medium | PQ2_0 | 0.019136 | 0.011027 | text equal |
| medium | PTQ1_0 | 0.019516 | 0.009613 | ids equal |
| native-tool | PQ2_0 | 0.030501 | 0.013658 | text equal |
| native-tool | PTQ1_0 | 0.021588 | 0.010731 | ids equal |
| multi-turn | PQ2_0 | 0.025973 | 0.013728 | text equal |
| multi-turn | PTQ1_0 | 0.079780 | 0.039584 | ids equal |

*Historical initial comparison, superseded by §19.* PQ2_0 text was
byte-identical to Q2_0 on all five prompts before token ids were available.
Separate Metal captures now establish token-id equality and
`packing_comparison.equivalent: true`.

Runtime, PrismML Q2_0 vs stock Q2_0:

| Prompt | Max abs | Token mismatches |
| --- | ---: | ---: |
| ordinary | 0.064398 | 0 |
| xhigh | 0.046744 | 0 |
| medium | 0.027454 | 0 |
| native-tool | 0.034707 | 1 |
| multi-turn | 0.043808 | 0 |

The native-tool divergence is at one of 24 positions after a common prefix
(stock token `364`, PrismML token `883`). No other stock prompt diverges.

## 8. Tolerances

Derived only from the comparisons above, observed maximum plus about 50 %
headroom:

* `stock_vs_prism_q2_0`: max abs 0.097 (observed 0.064398), max relative 0.053
  (observed 0.035035), max token mismatches 1 (observed 1).
* `q2_0_vs_default_packing`: max abs 0.120 (observed 0.079780), max relative
  0.066 (observed 0.043648), `max_token_mismatches: 0` with
  `blocked_reason: null`. The initial null value was replaced only after the
  Metal captures established zero mismatches; numeric bounds were not relaxed
  (§19).

## 9. Build identity

*The initial `prism_metal` unexecuted identity below is superseded by §19; the
actual Apple M6 build is executed.*

Two distinct CUDA identities are recorded:

* `executed_prism_cuda` — the **actual oracle build**: official
  `prism-b12220-41c86f7` release binary, GNU 11.4.0, `sm_86`, executed `true`.
  Its exact CMake/CCCL flags are not published; `cccl_version` is
  `not recorded (official prism-b12220 release binary)` and the profile env was
  unset.
* `prism_cuda` — the pinned CCCL v3.4.3 / GNU 16.2.0 testing build with the
  consumer flags. It compiled but was **not executed** (`executed: false`); its
  first CUDA initialization wedged the driver.

`stock_cuda` records the executed stock build (CUDA stub linked, CPU fallback).
`prism_metal` is build-identity only, `executed: false`. Recording the actual
oracle build separately prevents the unexecuted testing build from being
mistaken for the source of the numbers.

## 10. Backend environment

CUDA: RTX 3060 12 288 MiB, compute capability 8.6, GPU 0; RTX 3090 also
present. NixOS 26.05, Linux 6.18.57, driver 595.71.05, CUDA 12.9.86, cuBLAS
12.9.3.13. The initial Metal-unavailable statement is superseded by §19.

## 11. Exact commands

```bash
sha256sum /mnt/external/bonsai25-reference/models/Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf
sha256sum /mnt/external/bonsai25-reference/models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf
sha256sum /home/roche/projects/satyrn/Bonsai-demo/models/bonsai25-gguf/27B/Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf
```

PrismML Q2_0 (port 18102), PTQ1_0 (18101) and PQ2_0 (18100):

```bash
cd /home/roche/projects/satyrn/Bonsai-demo && \
LD_LIBRARY_PATH=/home/roche/projects/satyrn/Bonsai-demo/bin/cuda:/nix/store/skgbjcnihdrajvrkz55hd4p8hdpz6yrw-cuda12.9-cuda_cudart-12.9.79/lib:/run/opengl-driver/lib \
  bin/cuda/llama-server -m <MODEL> --host 127.0.0.1 --port <PORT> -ngl 99 -fa on \
  -c 4096 --jinja --spec-type draft-mtp --spec-draft-n-max 1 -np 1
```

Stock Q2_0, MTP on. `-ngl 99` was rejected by the stub CUDA driver for
ordinary/xhigh/medium; `-ngl 0 --spec-draft-ngl 0` was used for the explicit
CPU-only native-tool/multi-turn captures:

```bash
# ordinary/xhigh/medium
LD_LIBRARY_PATH=/tmp/bonsai25-stock-build/bin:/nix/store/skgbjcnihdrajvrkz55hd4p8hdpz6yrw-cuda12.9-cuda_cudart-12.9.79/lib \
  /tmp/bonsai25-stock-build/bin/llama-server -m /tmp/Q2-copy.gguf --host 127.0.0.1 \
  --port 18103 -ngl 99 -fa on -c 4096 --jinja --spec-type draft-mtp --spec-draft-n-max 1 -np 1

# native-tool/multi-turn, explicit CPU-only
LD_LIBRARY_PATH=/tmp/bonsai25-stock-build/bin:/nix/store/skgbjcnihdrajvrkz55hd4p8hdpz6yrw-cuda12.9-cuda_cudart-12.9.79/lib \
  /tmp/bonsai25-stock-build/bin/llama-server -m /tmp/Q2-copy.gguf --host 127.0.0.1 \
  --port 18103 -ngl 0 --spec-draft-ngl 0 -fa on -c 4096 --jinja \
  --spec-type draft-mtp --spec-draft-n-max 1 -np 1
```

Each prompt was rendered through `/apply-template` with the recorded
`messages`, `tools` and `chat_template_kwargs`, then submitted to `/completion`
with the recorded payload. Stock servers linked
`/nix/store/dzpydzqb6j1mw7wn9y7r2kzg80h2653j-cuda-merged-12.9/lib/stubs/libcuda.so.1`
and therefore could not touch the real driver.

## 12. Acceptance state

*The initial gate list is superseded by §19.* `reference_acceptance.complete`
and `matrix_complete` remain false; `model_hashes_match` is true. The current
blocked gates are only:

1. `raw-selected-logits-unavailable` — only selected-token log-probabilities
   are exposed.
2. `prism-ptq1_0-mtp-off-run` — no PrismML PTQ1_0 MTP-off capture.
3. `prism-cccl-v3.4.3-testing-build` — pinned testing build not executed.
4. `consumer-cuda-profile` — the reference runtime's RTX 4090 preset env and
   `--spec-draft-n-max 3` were not exercised. This is a reference-only gate,
   not the passing native consumer `3/0` adoption run.

The six Metal/token gates closed by the new evidence are listed in §19.

## 13. Verification

```text
python -m json.tool tests/e2e/bonsai25/reference.json   # exit 0
pytest tests/e2e/model_free/test_bonsai25_corpus.py -q   # 53 passed
pytest tests/e2e/model_free --cov ... --cov-fail-under=100 -q
                                                        # 343 passed, 100%
prek run --all-files --show-diff-on-failure             # all hooks passed
```

TDD evidence: the focused module first failed at collection with
`ImportError: cannot import name 'corpus'`, then produced
`3 failed, 26 passed` and a later `1 failed` against the unfinished
implementation. The final round additionally ran the 50-test module against the
older version-1 contract and observed `44 failed, 6 passed`, proving that the
new checked-in-reference, matrix, recomputation and fingerprint tests reject
the incomplete contract. The same tests pass against `format_version` 2.

## 14. Incidents

During early recovery a broad `pkill -f 'bin/cuda/llama-server'` also stopped
the pre-existing Bonsai demo server on port 8080. It was not restarted and no
user-owned service was intentionally targeted. Later runs used exact
worker-owned PIDs only.

The pinned CCCL v3.4.3 testing build compiled, but its first CUDA
initialization blocked in the driver and left worker-owned processes in `D`
state; the NVIDIA driver stopped answering `nvidia-smi`. No further CUDA probe
was run. The official `prism-b12220` release binary produced every PrismML
oracle before that wedge and its identity is recorded separately.

## 15. Remaining live evidence

*Historical capture status; the Metal items are superseded by §19–§24. The
other blocked gates remain.*

Metal live capture, PQ2_0 MTP-off token ids, PQ2_0 MTP-on payload, three
MTP-off runtime captures, execution of the pinned CCCL v3.4.3 testing build,
the consumer RTX 4090 profile, and raw selected logits remain unavailable.
None is fabricated or inferred here.

## 16. Task 2 host oracle and Q2_0 validation

Status: **DONE_WITH_CONCERNS.** Stage 0 fingerprinting, Q2_0 layout checks, the
Bonsai sampling/reasoning ABIs and the independent host oracle are implemented
and verified on the host. No Metal or CUDA kernel, packing, or live-model stage
was executed, and no live inference is claimed.

### Baseline

| Item | Value |
| --- | --- |
| Outer `HEAD` before Task 2 | `984b902` |
| Native `qwen35` tip before Task 2 | `1dcde4ff` (`0018` Q6_K `__dp4a`) |
| Patch count before Task 2 | 18 |
| Baseline reconstruction | `tools/ds4-check.sh --model qwen35`, exit 0 |

`ds4-sync` was not re-run once the tree held uncommitted work; the pinned tip,
patch count and clean reconstruction were taken from the existing materialized
tree.

### Native patch and export

| Item | Value |
| --- | --- |
| Native commit | `ba55017e` `Add Bonsai 2.5 host transforms and Q2_0 graph validation` |
| Export | `ds4-export` writes `patches/qwen35/0056-Add-Bonsai-2.5-host-transforms-and-Q2_0-graph-valida.patch` |
| Generated tip | `.ds4/tree/.git/ds4-state` `EXPORTED_HEAD=ba55017e` (not staged) |
| Reconstruction after export | `tools/ds4-check.sh --model qwen35`, exit 0 |
| Outer commit | `feat(ds4): add the Bonsai host graph oracle` (committed with this section) |

The export also refreshed the `From` hash and `[PATCH n/56]` header of the
earlier 18 patches; their diffs are unchanged apart from those generated lines.

### Implemented surface

* `DS4_VARIANT_BONSAI25 = 8` in `ds4.h` (the enum moved out of `ds4.c` so the
  public ABI has a declared return type) plus `ds4_engine_model_variant()` and
  `ds4_engine_has_reasoning_effort()`.
* Stage 0 fingerprint in `ds4.c`: `prism.hadamard` version 1, block 1024,
  transform/axis/sign-mode/grouped-GDN validation, the exact sign widths
  `[5120, 6144, 17408]`, the canonical sign-table SHA-256 recomputed over the
  compact JSON sign list (with an optional GGUF digest key required to agree
  when present), the inverse `token_embd` rule, forward `output.weight`,
  `blk.0.attn_qkv.weight` and `blk.0.ffn_down.weight`, every named folded
  Q2_0 tensor, the optional MTP block, and the Q2_0 byte layout. The shared
  `ds4_sha256` helper moved to `ds4_image.h`. Qwen3.5 packs (with and without
  MTP) stay `DS4_VARIANT_QWEN35`; partial or differently packed Bonsai
  metadata is an explicit load error. The pinned artifact omits
  `tied_output` and `sign_table_sha256`, so an absent `tied_output` means the
  derived untied default; a present value must be boolean false.
  (Controller ruling on fix round 1: both keys are canonical derived
  fingerprint values, not mandatory serialized GGUF keys.)
* Bonsai thinking defaults `1.0/0.95/20/0` in `ds4_engine_sampling_defaults`;
  Qwen defaults unchanged.
* Bonsai model validation fails when its chat template has no
  `reasoning_effort`; `ThinkMode.HIGH` renders the exact `xhigh` instruction and
  `ThinkMode.MEDIUM` renders no extra text while capability stays true.
* `tests/bonsai25_test.[ch]` independent double references and
  `tests/test_bonsai25_host.c` host suite (FWHT 2/4/8/16, block 0/3 rejection,
  norm preservation, inverse round-trip, sign involution, one/two-token tiny
  graph, wrong-sign and wrong-direction fault injection, Q2_0 overflow/oversize
  refusal, fingerprint matrix with one refusal per omitted/mutated contract
  element, context limit, ABI checks). `tests/bonsai25_signs.h` packs the
  reviewed sign table so every fixture carries the real 27B signs.
* `tests/test_qwen35_oracle.c` gains inventoried block-1024 Bonsai rows and its
  wrong-sign/wrong-direction fault injections; `DS4_QWEN35_ORACLE_HOST_ONLY=1`
  keeps the host rows runnable when the device driver cannot initialize.
* `tests/test_qwen35_host.c` requires Q2_0, PQ2_0 and PTQ1_0 to stay refused by
  the Qwen dense gate.

### Verification

```text
make -C .ds4/tree test-bonsai25-host                       # pass
make -C .ds4/tree test-qwen35-host                         # pass (host gate)
DS4_QWEN35_ORACLE_HOST_ONLY=1 ./tests/test_qwen35_oracle   # pass, host rows
DS4_BONSAI25_Q2_0_GGUF=.../Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf \
  ./tests/test_bonsai25_host     # pass, real-Q2_0 metadata/fingerprint/template
CUDA_ARCH=sm_86 tools/ds4-check.sh --model qwen35 --build --backend cuda
                                                           # pass, 61 patches
make -C .ds4/check/qwen35 test-bonsai25-host               # pass
make -C .ds4/check/qwen35 test-qwen35-host                 # pass (host gate)
DS4_QWEN35_ORACLE_HOST_ONLY=1 .ds4/check/qwen35/tests/test_qwen35_oracle
                                                           # pass, host rows
prek run --all-files --show-diff-on-failure                # all hooks passed
bash tests/ds4_tools_test.sh                               # 50 passed
pytest tests/e2e/model_free --cov ... --cov-fail-under=100 # 490 passed, 100%
```

The real-Q2_0 check reads the inventoried 7 912 178 944-byte artifact's
metadata, detects `DS4_VARIANT_BONSAI25`, reports `context_length` 262 144
without a lower clamp, and confirms the template capability. It loads no
weights, runs no inference, and exercises no device. It is a native
metadata/fingerprint/template check only: overall Stage 0 remains blocked and
`reference_acceptance.complete` stays `false`.

### Fix round 1

The review found the fingerprint too permissive and the RF1 wrong-direction
fixture passing through the inverse-list error. Both are fixed in patch 0056
(native `013d6c7c`, exported as patch `0056` in this commit): exact block/width/sign-digest contract,
required forward directions, and a fixture that keeps `token_embd` in the
inverse list while listing it forward. Each guard was disabled once to prove
its fixture fails without it (block size, tied output, sign widths, sign
digest, forward omissions, forward direction all reported "was accepted").

Host verification is CPU-only, including the real-Q2_0 metadata check. The
Linux Makefile's `test-qwen35-host` and
`test-qwen35-oracle` link the CUDA objects with `nvcc`, which is absent in
this devenv; those two binaries were linked with `gcc -lcudart -lcublas`
against the already-built, source-identical `ds4_cuda.o`/MMQ objects. No
`nvcc`, no CUDA runtime call and no device initialisation occurred; the
oracle ran with `DS4_QWEN35_ORACLE_HOST_ONLY=1`.

### Blockers and unadopted stages

The NVIDIA driver remains wedged exactly as recorded in section 14. Earlier
worker-owned oracle attempts without the host-only switch remain in
uninterruptible (`D`) sleep; PIDs 2689988/2689989 were left untouched and a
later orphaned PID 2906872 is still `D` after the fix-round build attempts. It
was not retried, waited on, or killed. CUDA initialization in this environment blocks, so
`test-qwen35-graph`, the device half of `test-qwen35-oracle`, and every CUDA
oracle/quant target were **not** run and are **not** claimed. Metal was not
built or run on this Linux host. Q2_0 device transforms, PQ2_0/PTQ1_0 packing,
and live token/logit parity remain Tasks 3 and later.

## 17. Task 6 CUDA partial: PTQ1_0 weight products

*Historical CUDA-partial status; the Metal ordinary-decoding gate is
superseded by §22–§24.*

Status: **DONE for the CUDA partial only.** Full Task 6 remains pending its
Metal ordinary-decoding gate. This stage implements PTQ1_0 loading, host
reference decoding and CUDA weight products; it makes no Metal, MTP, adoption,
resident-execution or performance claim.

### Artifact and environment

| Item | Value |
| --- | --- |
| Artifact | `/mnt/external/bonsai25-reference/models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` |
| SHA-256 | `e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431` |
| Size | 6 232 818 944 bytes |
| GPU | NVIDIA GeForce RTX 3060, 12 288 MiB, compute capability 8.6 (`sm_86`) |
| Driver | 595.112.07 |
| CUDA | 12.9.86 |
| Host | Linux 6.18.65 x86_64 |

The hash equals `models.cuda.target.sha256` in
`tests/e2e/bonsai25/reference.json`; the live harness selects a packing by
hash only and never falls back. A fresh `sha256sum` is recorded in
`evidence/task6-cuda-artifact-sha256.txt`.

### Functional-only host-mapped limitation

On this 12 GiB card the engine logs `CUDA residency skipped: 5.80 GiB model +
6.00 GiB reserve exceeds 9.07 GiB free; weights stay host-mapped`
(`evidence/task6-cuda-live-ptq1-full.log`). The live result below is
functional parity for host-mapped weights. It is not evidence of resident
weight execution or of performance.

### Focused and reconstructed results

The focused native head is `7cc1d754ca122d580470bc7f36d0bcd3b105fb12`;
the outer commit is this section's commit. The exported head reconstructs as
`25746deb3a15da936ef31a74c031d807c1a72cdf`. The review fix rounds added
entry-point coverage that unlaunchable PTQ1_0 grids are refused before weight
resolution/cache mutation, and made the live contract fail closed on duplicate
hashes, invalid tolerance fields and invalid token limits; PTQ1_0 rejects
every missing or non-null token-limit field because that tolerance is
unfrozen, while Q2_0 keeps its previous defaults. The grid test's resolution
counter uses relaxed atomics. The approved-slice polish round added true
absent-key self-tests (in addition to the null cases), recorded the exact
fix-2 reconstructed sanitizer/live commands in the evidence manifest, and
corrected the PTQ1_0 comment to 5.8 GiB; production code is unchanged. Patch
0059 also carries the mandatory `Upstream:`, `Retire-when:` and
`Carried-commits:` trailers.

| Gate | Focused | Reconstructed |
| --- | --- | --- |
| Host PTQ1_0 reference and real artifact | pass (`task6-cuda-fix3-native-tests.log`, host suite) | pass (`task6-cuda-fix3-recon-tests.log`) |
| Host Q2_0, PQ2_0, PTQ1_0 metadata/fingerprint/template | pass (`task6-cuda-fix3-native-tests.log`, host suite) | pass (`task6-cuda-fix3-recon-tests.log`) |
| CUDA product suite | pass (`task6-cuda-fix2-focused.log`) | pass (`task6-cuda-fix2-recon-focused.log`) |
| `compute-sanitizer --tool memcheck` | 0 errors, version 2025.2.1.0 (`task6-cuda-fix2-sanitizer.log`) | 0 errors (`task6-cuda-fix2-recon-sanitizer.log`) |
| qwen35 host/oracle | pass (`task6-cuda-fix2-qwen.log`) | pass (`task6-cuda-fix2-recon-qwen.log`) |
| qwen35 CUDA quant/recurrent/attention | all pass (`task6-cuda-fix2-qwen.log`) | all pass (`task6-cuda-fix2-recon-qwen.log`) |

The host test compares its own decoder with slices produced by the pinned
upstream `dequantize_row_ptq1_0`
(`task6-cuda-ptq1-ffn_down-4blocks.txt`,
`task6-cuda-ptq1-qkv-1block.txt`; provenance
`evidence/task6-cuda-evidence.md`). The CUDA suite compares every shape against
an independent double-precision ternary product reference at `1e-4` relative
scale, including rows 1/2/4/8/31/32/33, tail shapes, ternary levels, graph
oracle and pre-launch refusals.

### Exact live parity

Command, MTP off:

```bash
timeout 2400 tools/ds4-cuda.sh env \
  BONSAI25_BACKEND=cuda \
  BONSAI25_DEVICE_NAME='NVIDIA GeForce RTX 3060' \
  BONSAI25_MTP_MODE=off \
  BONSAI25_MODEL=/mnt/external/bonsai25-reference/models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf \
  BONSAI25_REFERENCE="$PWD/tests/e2e/bonsai25/reference.json" \
  .ds4/tree/tests/test_bonsai25_live
```

Exit 0. Five of five prompts pass with the complete 24-token greedy
continuation: worst selected-log-probability absolute delta `0.048434`
against the recorded bound `0.120000`, worst relative delta `0.034661`
against `0.066000`, and `0` greedy-token mismatches
(`evidence/task6-cuda-fix2-live-ptq1.log`). The reconstructed run matches:
5/5, same deltas, 0 mismatches
(`task6-cuda-fix2-recon-live-ptq1.log`). The native runs are MTP-off; the
selected `prism-cuda-on-*` references are MTP-on, and the PTQ1_0 MTP-off
reference cell is contractually blocked. These are native-off versus
recorded-MTP-on comparisons, not off/off parity. The harness refuses any MTP
mode other than `off` (`task6-cuda-fix2-rf5-mtp.log`).

### PQ2_0 on CUDA (RF5)

Opening the PQ2_0 Metal artifact on the CUDA build exits 2 with
`unsupported embedding or output head type 142 (the Bonsai 2.5 PQ2_0 Metal
packing has no dispatch in this build)`: a clear packing/backend refusal with
no fallback (`evidence/task6-cuda-fix2-rf5-mtp.log`; reconstruction
`task6-cuda-fix2-recon-rf5-mtp.log`).

### Q2_0 preservation

The bounded ordinary-only Q2_0 run exits 0 with 1/1 prompt, `0.043278` abs,
`0.018606` rel and 0 token mismatches (`task6-cuda-fix1-live-q2_0-ordinary.log`;
process/GPU samples in `task6-cuda-fix1-live-q2_0-ordinary-monitor.log`). The
earlier full Q2_0 attempt hit `timeout 2400` with no prompt result
(`task6-cuda-fix1-live-q2_0-timeout.log`). The timeout explanation is supported
by the ordinary parity run and historical timing, not a fresh full Q2_0 pass:
the monitored ordinary run used 100% GPU and passed in about four minutes,
while the earlier complete Q2_0 evidence records prefill times of
216/287/162/1078/300 seconds. That prefill sum is 2043.7 s (34.1 minutes);
including decode the historical total is 2187.4 s (36.5 minutes)
(`evidence/live-full-parity-3060.log`). The 2400 s full-corpus bound was too
tight; this remains a residual validation limitation.

### Portable gates

On the final outer commit containing this section: complete static `prek` gate
pass (`evidence/task6-cuda-fix3-static.log`), shell suite `50 passed, 0 failed`
(`task6-cuda-fix3-shell.log`), and model-free pytest `490 passed`, 100.00%
coverage (`evidence/task6-cuda-fix3-modelfree.log`). These portable gates do
not prove native or live parity; the CUDA and live logs above are the
acceptance evidence.

### Pending

The Metal Step 5 ordinary-decoding gate remains pending for a colleague. No
Metal kernel, Metal target, Metal live result, MTP execution, weight adoption,
resident execution or performance result is implemented or claimed here.

## 18. Task 7 shared native contract and Task 8 CUDA MTP

*Historical pre-Metal status; Task 7's Metal implementation and gates are
completed in §20–§24.*

Status: **partial slice complete; Task 7 not complete.**

Patch 0060 `Add Bonsai 2.5 built-in MTP on CUDA` (SHA-256
`492fcde0adbcb86b674afebbc91c1bd60cb3d7152b90bb105331b991a7929851`) adds the
frozen native ABI, NextN loading, chained drafting, target verification,
commit/discard accounting, RF3 state replay and the CUDA kernels. Python policy,
DFlash behavior, Metal code and Metal defaults are unchanged.

### Native contract

Modes are `OFF=0`, `AUTO=1`, `ON=2`. Native CUDA AUTO resolves `3/0.1`; the
RTX 3060 consumer/live profile is explicit `3/0`. `draft_tokens=0` means the
backend default; `p_min=NaN` is the only unset sentinel, while finite values
must be in `[0,1]`. Invalid modes, caps, p-min values, missing/wrong NextN
tensors and invalid vocabulary maps fail before session, target or MTP state
mutation. The 15 required MTP tensors are validated; a checkpoint naming a
separate `nextn.shared_head_head` or `nextn.embed_tokens` draft-vocabulary
tensor is rejected rather than bound. On a plain checkpoint AUTO falls back off
and ON fails clearly; OFF accepts an MTP checkpoint but never drafts. The
optional real plain-model test was not run because no pinned plain artifact is
present; the RF4 policy coverage is a host metadata fixture.
`ds4_engine_model_variant` is now declared `int`, matching its implementations
and the Task 9 `ctypes` shape.

RF3 round-trips the target verifier cache and MTP KV/hidden/cursor through
payload, snapshot save/load and rewind by replaying committed tokens. Real CUDA
tests compare continued generation against an uninterrupted control. An
independent review found that the shared refusal predicate checked only the
legacy verify; it now also rejects every state operation while a built-in MTP
verify is open, before mutation or I/O.

### CUDA verification

CUDA runs one multi-row target dispatch per draft block over
`[anchor, draft...]`, records the actual row count at the `qwen35_graph_verify`
dispatch boundary and has no serial fallback. The live tests exercise rows
`2,4,5,8`, full/partial/zero acceptance, mismatch replacement, discarded tails,
chained drafting and same-build off/on token equality. Instrumentation
requires `serial_calls=0`; a test hook forces a row-wise path and proves the
lifetime serial counter detects it.

### Final reconstruction results

Reconstructed native head `5e69647fa562dbd95485a7528822986506807d7d`. On the
RTX 3060 with the PTQ1_0 artifact
`e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431`:

- `tests/test_bonsai25_mtp`: exit 0.
- `tests/test_bonsai25_mtp_cuda`: exit 0; off/on token-equal with asserted
  full/partial/zero/mismatch categories, `verify_calls=6`, `verify_rows=24`,
  `max_rows=4`, `serial_calls=0`; RF3 snapshot round-trip token-equal;
  open-verify refusals `refused=8`, continued generation token-equal.
- `test-qwen35-cuda-quant/recurrent/attention`, `test-qwen35-host` and
  `test-qwen35-oracle`: exit 0.
- Compute Sanitizer `2025.2.1.0 (build 35969825)` memcheck with
  `--leak-check=no` on both `tests/test_bonsai25_cuda` (ops) and the real-model
  `tests/test_bonsai25_mtp_cuda` sanitizer profile: both exit 0,
  `ERROR SUMMARY: 0 errors`.
- Five-prompt PTQ1_0 live harness at `ctx=4096`, temperature 0: OFF 5/5,
  AUTO `3/0.1` 5/5, consumer ON `3/0` 5/5, all with 0 token mismatches,
  worst abs delta `0.048434` and rel delta `0.034661`. AUTO and consumer ON
  each offered `104` per-prompt drafts, made `37` per-prompt verify calls over
  `141` per-prompt rows with `max_rows=4` and `serial_calls=0`; the original
  `320`/`114`/`434` summary totals were cumulative endpoints summed across
  prompts (corrected in the Task 1 section below).
- Supplemental same-build Python off/on driver: 24/24 token equality on all
  five prompts with `MTPStep`.

Logs are listed in
`.superpowers/sdd/2026-11-29-bonsai-2-5-27b/evidence/task8-cuda-mtp-evidence.md`.

### Portable gates

Complete static `prek` gate pass; shell suite `50 passed, 0 failed`;
model-free pytest `490 passed` with `100.00%` branch coverage.

### Task 11 CUDA demo defaults

Status: **adopted for the recorded CUDA gates.** Patch 0061
`Fix short MTP continuation syncs on CUDA` and the other Bonsai CUDA patches
are adopted. The completed Task 8 patch 0060 commits were not amended. Patch
0063 separately fixes a pre-existing Qwen/CUDA residency-budget defect found
by the final Qwen regression; it is not a Bonsai regression. Metal acceptance
remains separate and is not claimed here.

The previous default-context (`ctx=100000`) same-process live file reported
`1 passed, 1 failed`; the second case hit
`ds4: qwen35 verify buffer allocation failed` after
`ds4: CUDA tensor alloc failed: out of memory` at `5.80 GiB model + 6.00 GiB
reserve` against `7.91 GiB free`. A teardown probe at `ctx=4096` returned VRAM
to baseline after each close (`3962 -> 5725 -> 4073 -> 5773 -> 4121` MiB), so
there was no proven leak.

Tracing the same-process flow found a functional bug in the short continuation
path. After an MTP commit at checkpoint `1799`, the host appended EOS and the
save payload synced that one token. The forward selected the MMA kernel mode
because MTP was active, which the graph also uses for verify, and the
`verify != OFF` test made it store a verify seed instead of catching the MTP
cache up. The checkpoint advanced to `1800` while `cache_pos` stayed `1799`;
the next sync reset the MTP cache to zero and the following 17-token
continuation failed at token `1800`. Patch 0061 keys the catch-up and the
verify-host logits read on the actual verify call (`qwen35_no_write_back`), not
the kernel mode. Short ordinary forwards keep the MMA row arithmetic and now
catch the cache up; a real verify still seeds the commit path. The native
regression commits one MTP block, syncs one continuation token, then requires
the next sync and draft to keep working. It fails before the fix
(`the MTP cache did not survive a short continuation sync`) and passes after
it.

Patch 0062 `fix(ds4): rebuild built-in MTP after checkpoint reactivation`
removes the remaining state-integrity refusal: after `OFF`, the next explicit
`ON` at a synchronized checkpoint allocates a fresh MTP cache and replays the
committed transcript through the ordinary sync path. This includes ordinary
generation performed while MTP was off. A replay failure drops the fresh cache,
invalidates the session and leaves MTP off rather than publishing a partly
initialized state. The native regression now covers `OFF -> ON` immediately
after a prompt and after plain generation; both require three drafts, nonzero
accepted drafts and bounded-continuation token equality. The agent gate records
the resolved `cuda-consumer-rtx4090` policy as explicit `3/0`, requires positive
offered/accepted deltas and asserts the native device capability is `86`.

The complete default-context live file then passed with `8.98 GiB free` at
engine startup on the same RTX 3060: `6 passed`, including ordinary text, xhigh thinking, medium
reasoning effort, native tools, multi-turn, the `/dflash on` atomic refusal and
unchanged continued generation. The live helper was also corrected to inspect
only feedback produced by the current dispatch; it had been re-reading the
earlier expected `/dflash on` refusal. This is a test harness fix, not a
tolerance change. Native payload/snapshot RF3 round-trips and open-verify
refusals belong to `test_bonsai25_mtp_cuda`, not the Python six-test file; the
Python matrix does not call payload/snapshot APIs while a verify is open.

The consumer native live harness passed `5/5` with explicit `3/0`, `104`
per-prompt drafts offered, `37` per-prompt verify calls over `141` rows (the
raw summary's `320`/`114`/`434` were cumulative endpoints), `max_rows=4`,
`serial_calls=0`, worst absolute log-probability delta `0.048434` and relative
delta `0.034661`, and zero token mismatches. Compute Sanitizer `2025.2.1.0
(build 35969825)` memcheck with `--leak-check=no` reported `ERROR SUMMARY: 0
errors` on both `tests/test_bonsai25_cuda` and the
`tests/test_bonsai25_mtp_cuda` sanitizer profile, which also exercises a
checkpoint MTP rebuild (`reactivated_drafts=3`). `test-qwen35-host`,
`test-qwen35-oracle`, `test-qwen35-cuda-quant`, `test-qwen35-cuda-recurrent`
and `test-qwen35-cuda-attention` also exited zero.

Limitation: the default `ctx=100000` profile needs roughly `8.4 GiB` of free
device memory on this 12 GiB card because the `5.80 GiB` weights stay
host-mapped and the KV/buffers plan is `6.11 + 1.09 GiB`. The passing run started with
`8.45 GiB` free; the earlier `7.91 GiB`-free attempt could not allocate the
verify buffers. Close other GPU consumers before the gate. This is a capacity
limit, not a context or tolerance reduction.

### Qwen live regression status

Status: **the final fixed-build CUDA serial behavioral regression passes on
the RTX 3090; no CUDA DFlash or CUDA/Metal parity claim is made.**
Both pinned files now exist under `/mnt/external/models` and match the approved
identities by direct SHA-256 (`evidence/task11-qwen-current-hashes.log`;
download provenance
`.superpowers/sdd/2026-11-29-bonsai-2-5-27b/evidence/task11-qwen-download.log`):

| Role | File | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| Target | `Qwen3.8-27B-Q4_K_M.gguf` | 16 810 714 336 | `e00082f779fa385cee8c68a3ec8833a75778cc87272240b942f74e0b8243e520` |
| Drafter | `dflash-Qwen3.8-27B-Q4_0.gguf` | 1 094 346 080 | `0a994382adf17c720c9e5d4292f57344f3b445f058d3e9d5b0f601ae7d6ca3c4` |

So the earlier "pinned inputs unavailable" limit is closed: the approved
identity check passes against both files. The final serial run below loads
only the target, with no drafter and DFlash off. The drafter-loaded failures
below are diagnostic results from an existing Qwen DFlash fixture, not Bonsai
requirements.

`evidence/task11-qwen-capabilities.log` ran the default `ctx=100000` profile and
the Qwen engine open failed after `1115.74 s` with
`CUDA model arena alloc failed for tensor-span:7 (979.49 MiB chunk): out of
memory`, after logging `15.66 GiB model + 6.00 GiB reserve exceeds 8.13 GiB
free; weights stay host-mapped`. No live serial prompt generation was reached;
the only collected case, `test_native_qwen_sampling_defaults`, fails inside
`ds4_engine_open` with `ds4_engine_open failed (1)`. On this 12 GiB card the
default-context Qwen profile cannot prepare its tensor spans, so the pinned live
Qwen prompt set is still not executed by that run. Because this configuration
loads the DFlash drafter, it is not the correct CUDA serial acceptance
configuration.

Two additional probes separate context capacity from drafter-loaded cache
pressure. With `ctx=4096`, the pinned drafter still loaded and DFlash explicitly
off, open still failed during tensor-cache preparation at span 8 (`998.21 MiB`):
`evidence/task11-qwen-ctx4096-serial.log`. A smaller context alone therefore
does not fix the drafter-loaded open.

The reduced-context serial-only probe then omitted the drafter, kept DFlash off
and passed: `evidence/task11-qwen-ctx4096-no-drafter.log` records `sm_86`, the
expected Qwen sampling defaults, 16 generated tokens, transcript alignment and
`66.115 s` generation time. Its memory plan is `KV 0.25 GiB + buffers 1.09 GiB`
at `ctx=4096`. This is useful live serial Qwen regression evidence, but it does
not complete the formal CUDA serial prompt set.

The RTX 3090 then passed a pinned serial prompt at the default `ctx=100000`:
`evidence/task11-qwen-rtx3090-serial-limit-stop.log` uses no drafter and DFlash
off. The `limit-and-stop` case generated 28 tokens, reached its expected
`stop_token`, preserved transcript alignment and took `64.766 s`. The run also
matched the pinned sampling defaults and reported exact `sm_86` identity. Its
memory plan is `22.84 GiB`: host-mapped model `15.65 GiB`, KV `6.11 GiB` and
buffers `1.09 GiB`. This closes the default-context serial hardware question
for this prompt, but it does not complete the remaining parser and generation
cases.

The earlier DFlash parity attempt (`evidence/task11-qwen-dflash-parity.log`)
aborted in setup on a one-off identity mismatch: that fixture run reported
target SHA-256 `167033b878f4...` for
`/mnt/external/models/Qwen3.8-27B-Q4_K_M.gguf` while requiring the approved
`e00082f7...`. The mismatch did not reproduce: the later direct hash matches the
approved value, and `evidence/task11-qwen-current-hashes.log` records unchanged
inode, size and timestamps across both checks. The identity gate was neither
weakened nor bypassed, and that parity attempt is not counted as valid live
evidence.

Non-Metal builds keep the existing DFlash draft/verify refusal paths: the
drafter kernels are defined only in `ds4_metal.m` behind `DS4_HAS_QWEN4_METAL`,
`ds4_engine_verify_rows` returns `0`, and the non-Metal `ds4_session_verify`
stub refuses with `verify is not supported in this build`. This is unchanged
Qwen behavior, not missing Bonsai functionality. Bonsai uses its built-in MTP
head and must not reuse the Qwen DFlash sidecar. A CUDA DFlash port is out of
scope and does not block Task 11. Qwen DFlash live regressions belong to the
Metal regression gate. The final serial Qwen run below closes the scoped CUDA
Task 11 gate without changing that exclusion.

### Task 11 review fixes

Status: **green on the native and portable gates; the final Qwen CUDA serial
run is recorded below.** This round fixed two review findings and restored the
patch-ledger trailers.

* The pre-session property regression is fixed:
  `SatyrnEngine.device_compute_capability` cast the session and raised
  `AttributeError: 'NoneType' object has no attribute 'on_worker'`
  (`evidence/task11-review-fixes-red.log`); it now returns `None` until a
  session exists, leaving the closed and open-session results unchanged.
* The live Bonsai identity expectations are per selected profile instead of
  CUDA-wide: `metal-demo-default` `1/0.6`, `cuda-datacenter-blackwell` `3/0.1`
  and `cuda-consumer-rtx4090` `3/0.0`. The `sm_86` capability assertion stays
  CUDA-only, so the CUDA gate is not weakened.
* Patch 0062 regains the mandatory `Upstream:`, `Retire-when:` and
  `Carried-commits:` trailers.

| Item | Value |
| --- | --- |
| Native metadata-only amend | `922699dac036697ff40a1b745866476111dc256c` -> `e8d0b1cb5770c7a3982d347e12aa988819819b9e` |
| Amend diff | `git diff 922699da e8d0b1cb --stat` empty: no source or tree byte changed |
| Outer commits | `9d64d8a1dc9fc910270e6487a1332f1e1a5f9868` (patch ledger), `0314b489e23e37579a0368523c0dcc651abc1076` (capability and profile fixes) |

The amend only reworded the native commit message and regenerated patch 0062,
whose `From` hash and body changed while every hunk and all 24 other patch files
stayed byte-identical.

| Gate | Result |
| --- | --- |
| focused model-free | `40 passed` (`evidence/task11-review-fixes-focused.log`) |
| model-free + coverage | `492 passed`, `100.00%` branch coverage (`evidence/task11-review-fixes-coverage.log`) |
| `prek run --all-files --show-diff-on-failure` | all hooks passed (`evidence/task11-review-fixes-static-gate.log`) |
| `bash tests/ds4_tools_test.sh` | `50 passed, 0 failed` (`evidence/task11-review-fixes-shell-suite.log`) |
| `bash tools/ds4-check.sh --model qwen35` | exit 0 (`evidence/task11-review-fixes-check.log`) |
| `tools/ds4-cuda.sh env CUDA_ARCH=sm_86 uv run --frozen bash tools/ds4-check.sh --model qwen35 --build --backend cuda` | passed (`evidence/task11-review-fixes-reconstruction-build-sm86.log`) |

The reconstruction build compiles the CUDA objects with `nvcc --use_fast_math
-arch=sm_86`, links `libds4.so` and installs it for the live harness. Two earlier
attempts in the same sequence failed for harness reasons, not product reasons,
and are not counted as failures: `evidence/task11-review-fixes-reconstruction-build.log`
reported `ds4py: command not found` because `ds4py` was off `PATH`, and
`evidence/task11-review-fixes-reconstruction-build-cuda-uv.log` compiled without
`CUDA_ARCH=sm_86`, so `__dp4a` was undefined. The `sm_86` run above is the
reconstruction evidence.

### PR 49 CPU build regression fix

Status: **fixed and independently rebuilt.** Patch 0062 placed
`ds4_builtin_mtp_rebuild_at_checkpoint` outside `DS4_HAS_QWEN4_GPU` even though
its graph type and allocation helpers exist only inside that guard. The CPU
build failed with `unknown type name 'ds4_qwen4_gpu_graph'`. Native commit
`14c2c267ae96dd17399c56a4afb7b7fc951d2d07` adds the guard around only this
helper; its caller was already guarded. Outer commit
`c129dadbde0589a6d6cffbb2bb84bac74c364e8a` exports that two-line source change
without changing GPU behavior.

The focused qwen35 CPU build changed from the recorded failure to exit 0. The
complete CPU check/build, CUDA `sm_86` check/build, shell suite (`50 passed`),
model-free suite (`492 passed`, `100.00%` coverage) and static gate all passed.
Evidence files use the `evidence/pr49-cpu-build-fix-` prefix. The parent also
rebuilt qwen35 on CPU successfully
(`evidence/pr49-cpu-build-fix-parent-verification.log`). These are build and
portable results, not new live model evidence.

### Task 11 final CUDA adoption

Status: **adopted for the scoped CUDA gates.** Bonsai patches 0056-0062 pass
the recorded native, live MTP and Qwen behavioral regressions. Patch 0063
fixes the separate pre-existing Qwen/CUDA residency defect exposed by that
regression. No Metal or Qwen DFlash adoption is implied.

| Field | Final value |
| --- | --- |
| Native head | `9c81b0d38196a56d13943037ec5ec7e0bd718bf4` |
| CUDA library SHA-256 | `8638af6a391d96461b92da5a0935e251ecaf457695d0f7be4b9ac3035b2891d4` |
| Qwen target SHA-256 | `e00082f779fa385cee8c68a3ec8833a75778cc87272240b942f74e0b8243e520` |
| Hardware | NVIDIA GeForce RTX 3090, compute capability 8.6 (`sm_86`) |
| Runtime profile | `ctx=100000`, no drafter, DFlash off, serial `PlainStep` |

Patch 0063 replaces the constant-only residency margin with
`max(existing reserve, graph plan + 2 GiB)`. The final Qwen graph plan is
`7.19 GiB`, so the effective reserve is `9.19 GiB`. A 15.66 GiB model copy no
longer fits on the 24 GiB card at this context, so every serial session stayed
host-mapped instead of failing later during graph allocation. The deterministic
`DS4_CUDA_RESERVE_GIB=5` live gate changed from session-create OOM to successful
host-mapped generation. Evidence files use the
`evidence/task11-cuda-residency-fix-` prefix.

The final native head passed `test-qwen35-host`, `test-qwen35-oracle`,
`test-qwen35-cuda-quant`, `test-qwen35-cuda-recurrent` and
`test-qwen35-cuda-attention` (`evidence/task11-cuda-residency-fix-native-suites.log`).
The complete serial prompt run
(`evidence/task11-qwen-rtx3090-serial-prompt-set.log`) then passed seven probe
groups across eight sessions. Every completed session asserted `sm_86`, serial
`PlainStep`, and token/transcript/native-position alignment:

* Formal pinned-case serial passes: `limit-natural-stop`, `stop-sequence`,
  `parser-error`, and the think-budget baseline, soft-bias and forced-close
  sessions.
* Serial-specific variants: one-token `limit-max-tokens` with no sampling
  overrides matched the pinned native Qwen sampling defaults;
  `tool-close-serial-no-think` returned `tool_call_complete` with exactly one
  parsed `get_weather` call and arguments `{"city":"Tokyo"}`.

The original HIGH-thinking serial `tool-close` diagnostic remains unresolved
and is not counted as a pass. In attempt 3 it generated 128 tokens and ended in
`parser_error` with an incomplete tool stanza. That result alone does not prove
a parser implementation regression; a like-for-like reference would be needed
to distinguish backend token variation from a serial CUDA defect. No blanket
HIGH-thinking serial parity claim is made. Earlier harness failures and the
pre-fix residency OOM remain preserved in the numbered attempt logs.

No CUDA DFlash execution, draft/acceptance accounting, discarded-tail behavior
or serial/speculative parity is claimed. Those checks remain in the Metal
DFlash gate. This adoption also does not claim CUDA/Metal token parity,
performance parity or resident execution at `ctx=100000`.

The residency guard covers the engine-open graph estimate plus a safety margin,
not every possible dynamic expert/drafter/TP allocation or a direct C caller
that creates a session larger than the engine-open context. Satyrn and ds4-py
use the same context for open and initial session creation, which is the path
verified here. The 2 GiB margin is not a universal measured-peak guarantee.

Final portable gates also passed: complete CPU and CUDA `sm_86`
reconstruction/builds, shell suite `50 passed`, model-free suite `492 passed`
with `100.00%` coverage, and the complete static gate. Kimi reviews of the CPU
guard and patch 0063 both returned `Ready: yes`.

### Remaining

Task 7 Metal (implementation, defaults, live gates), Satyrn/Metal adoption and
full Task 12 remain pending. CUDA Task 11 is adopted for the scoped gates above;
the retained HIGH-thinking serial tool diagnostic and residency limitations are
recorded rather than hidden. Task 7 was not marked complete at this historical
checkpoint.

## Issue 56 PTQ1_0 CUDA performance

Status: **performance gate passed on the pinned RTX 3090 corpus.** This is a
separate optimization result; it does not complete the blocked reference matrix
or any Metal gate above.

### Implementation and identity

The initial acceptance range starts at `873b10f49cb0d7950eb4e9cdc78263025b1b8ed4`
and ends at `7ba89b04687f7b0645f70ac8359ecbcb0d510f7c`; its reconstructed native head is
`39c211ae83f56548f5fc35b2acc2d3264d7c3d30`. It adds Q8_1/DP4A MMVQ and tiled
MMQ PTQ1_0 products, then replaces generic narrow decode with a dedicated
planar-transposed activation layout and kernel. The final block dot uses an
explicit non-FFMA multiply/add because contraction changed the pinned
`native-tool` near-tie even though the integer products were equal. The scalar
implementation remains available through `DS4_CUDA_MMQ=0`.

| Field | Value |
| --- | --- |
| GPU | NVIDIA GeForce RTX 3090, `sm_86` |
| Compiler | CUDA 12.9.86, GCC 16.2.0, `nvcc --use_fast_math -arch=sm_86` |
| Model SHA-256 | `e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431` |
| Model input | `/tmp/PTQ-copy.gguf` |
| Reference | `tests/e2e/bonsai25/reference.json` |
| Generation | context 4096, `temperature=0`, `seed=1`, 24 tokens per prompt |
| MTP configuration | off, and on with three drafts and `p_min=0` |

### Correctness and portable gates

Both final live configurations passed all five prompts with zero token
mismatches and no truncated generations. The three-draft run exercised 114
verification calls, 434 verification rows and at most four rows per call. Its
worst deltas were `0.079053` absolute and `0.057912` relative, within the pinned
`PTQ1_0` tolerances. The native Bonsai CUDA suite passed in both the optimized
configuration and with `DS4_CUDA_MMQ=0`, using the appropriate independent Q8
and original FP32 oracles.

The complete static gate, `bash tests/ds4_tools_test.sh` (`50 passed`), and the
model-free suite (`493 passed`, 100% branch coverage) also passed. Raw native,
live and portable logs are under
`.superpowers/sdd/2026-12-05-bonsai-25-cuda-performance/` in the implementation
worktree; these local artifacts are not committed build output.

### Final benchmark

Each configuration ran one warmup followed by five fresh full-model measured
executions. Rates are total prompt tokens divided by total prefill time and
total generated tokens divided by total decode time for each execution. The
table reports median and inclusive range over the five measured executions;
there were no prompt-cache hits or failed prompts.

| MTP | Prefill tok/s, median (range) | Decode tok/s, median (range) |
| --- | ---: | ---: |
| off | 865.70 (841.11-867.82) | 61.08 (61.02-61.19) |
| on, three drafts | 633.06 (625.84-634.59) | 98.70 (98.55-99.38) |

For the three-draft configuration, mean ± sample standard deviation was
`631.17 ± 3.69` prefill tok/s and `98.92 ± 0.40` decode tok/s. Issue 56's
proposed minima are `244.54` and `88.36` tok/s respectively. **Every measured
three-draft pass exceeded both minima**, not just the median. The earlier
single-pass baseline was `31.46` prefill and `16.63` decode tok/s, so the final
medians are about `20.13×` and `5.93×` that baseline. The baseline is retained
only as a comparison point, not presented as a repeated measurement.

The benchmark loop was:

```bash
tools/ds4-cuda.sh make -C .ds4/tree CUDA_ARCH=sm_86 tests/test_bonsai25_live
for mode in off on; do
  for pass in 0 1 2 3 4 5; do  # pass 0 is warmup
    tools/ds4-cuda.sh env \
      BONSAI25_BACKEND=cuda \
      BONSAI25_DEVICE_NAME='NVIDIA GeForce RTX 3090' \
      BONSAI25_MTP_MODE=$mode BONSAI25_MTP_DRAFT_TOKENS=3 BONSAI25_MTP_P_MIN=0 \
      BONSAI25_MODEL=/tmp/PTQ-copy.gguf \
      BONSAI25_REFERENCE="$PWD/tests/e2e/bonsai25/reference.json" \
      .ds4/tree/tests/test_bonsai25_live \
      > ".superpowers/sdd/2026-12-05-bonsai-25-cuda-performance/bench-final-$mode-$pass.jsonl" \
      2> ".superpowers/sdd/2026-12-05-bonsai-25-cuda-performance/bench-final-$mode-$pass.log"
  done
done
```

The scope is one GPU architecture, one pinned model and five 24-token prompts.
It proves the issue's acceptance gate on that corpus, not parity or throughput
on other CUDA architectures, ROCm, Metal, longer generations, or arbitrary
prompts. No Qwen DFlash or server-level performance claim is added.

### Adversarial-review hardening

A fresh-context review of the complete implementation returned **With fixes**.
The review-hardened native head is
`69a7e7acbb2fc4301360469ebb8bd467a72d1dac`, exported as patches 0066-0073.
The outer commit containing this section carries the regenerated series.

- Planar row-tile ceiling division now uses unsigned arithmetic. Allocation-free
  tests cover a partial tile and `INT_MAX`; the test calls the same production
  geometry helper as the launcher.
- Every performance patch has `Upstream:`, `Retire-when:` and
  `Carried-commits:` trailers. Production patches record the exact ported
  reference, `PrismML-Eng/llama.cpp`
  `41c86f7d6d0ab27c5d0529958d7ee7aa3091309f` (`prism-b12220-41c86f7`).
- Exact activation fixtures remain, with added non-dyadic randomized coverage
  and two pinned half-way cases. Mutation checks proved that exact-division
  reversions fail the narrow and wide golden tests. The graph oracle now reads
  and quantizes the actual device-transformed `gxf` rows.
- CUDA and ROCm object prerequisites include the modified Bonsai and planar
  headers, preventing stale incremental binaries.

Canonical `ds4-export --force` and clean CPU/CUDA `sm_86` reconstruction builds
passed. The final optimized and `DS4_CUDA_MMQ=0` native suites both passed.
Fresh MTP-off and three-draft live runs each passed all five prompts with zero
token mismatches and no truncation. The benchmark was not repeated because the
only production change after the measured head is extreme-shape launch
geometry; quantization and dot-product arithmetic are unchanged.

A second fresh-context reviewer verified all four findings against outer commit
`2530cd35370d36a5429da318ae02d682996fb743` and native head `69a7e7ac`. Its
verdict was **Ready to merge: Yes**, with no new Critical, Important, or Minor
issues. The reviewer inspected the runtime logs and independently checked the
source, metadata, arithmetic, and matching reconstruction tree IDs.

### Decode-parity Task 1: per-prompt MTP counter correction

Status: **DONE.** The Bonsai live harness now snapshots the built-in MTP metric
APIs around each prompt's decode and reports checked per-prompt deltas. The
earlier `320` offered / `114` verify calls / `434` verify rows figures in this
report were sums of session-cumulative endpoint snapshots: the endpoint after
the fifth prompt was `104` / `37` / `141`, so later prompts appeared to add
every earlier prompt's work again. Recomputing differences from the same saved
log lines reproduces the per-prompt values below exactly.

Native head `814ea513e05ae54074203a680a3b49ce760abff8`, exported as patch 0074
`fix(ds4): report per-prompt Bonsai MTP metrics`. The patch carries
`Upstream: not offered, fork only`,
`Retire-when: the live Bonsai parity harness reports per-prompt MTP counters natively`,
and `Carried-commits: none (authored here)`. The downstream evidence commit
containing this section carries the regenerated series.

Host contract and RED/GREEN:

```bash
tools/ds4-cuda.sh make -C .ds4/tree CUDA_ARCH=sm_86 test-bonsai25-host
```

The pre-implementation stub `bonsai25_mtp_counters_delta` returned false after
a successful compile and link, so the host suite failed with
`bonsai25 host test: an ordinary MTP counter delta is accepted`. After the
checked subtraction, the same command exited 0 with
`all Bonsai 2.5 host tests passed`; the real-GGUF metadata checks remained
skipped because their environment variables were unset. The host test pins the
ordinary `{7,5,19,2}` to `{11,9,31,3}` delta `{4,4,12,1}`, equal endpoints,
null arguments, and refusal without output mutation when each of the four
counters moves backward.

Live evidence used the pinned PTQ1_0 artifact
`e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431` on
`NVIDIA GeForce RTX 3090`, `sm_86`, context 4096, and the recorded five
24-token prompts:

```bash
tools/ds4-cuda.sh env \
  BONSAI25_BACKEND=cuda \
  BONSAI25_DEVICE_NAME='NVIDIA GeForce RTX 3090' \
  BONSAI25_MTP_MODE=off \
  BONSAI25_MODEL=/tmp/PTQ-copy.gguf \
  BONSAI25_REFERENCE="$PWD/tests/e2e/bonsai25/reference.json" \
  .ds4/tree/tests/test_bonsai25_live
```

The MTP-off run exited 0: `5/5` prompts passed, `0` token mismatches, no
truncation, and all counter fields were zero. The equivalent run with
`BONSAI25_MTP_MODE=on BONSAI25_MTP_DRAFT_TOKENS=3 BONSAI25_MTP_P_MIN=0` exited
0: `5/5` prompts passed, `0` token mismatches, no truncation, worst absolute
delta `0.079053`, worst relative delta `0.057912`, `max_rows=4`, and
`serial_calls=0`. Its per-prompt counters are:

| Prompt | drafts_offered | verify_calls | verify_rows | max_rows | serial_calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| ordinary | 23 | 8 | 31 | 4 | 0 |
| xhigh | 20 | 7 | 27 | 4 | 0 |
| medium | 23 | 9 | 32 | 4 | 0 |
| native-tool | 18 | 6 | 24 | 4 | 0 |
| multi-turn | 20 | 7 | 27 | 4 | 0 |
| **Sum** | **104** | **37** | **141** | **4** | **0** |

The deltas sum exactly to the corpus totals and are nonzero for every prompt.
The per-prompt offered/call/row sequences (`23,20,23,18,20`,
`8,7,9,6,7`, `31,27,32,24,27`) do not repeat or grow with prompt index, so no
cumulative endpoint was carried into a later prompt. Raw logs are under
`.superpowers/sdd/2026-12-06-bonsai-25-decode-parity/`.

### Decode-parity Task 2: paired F32 GDN alpha/beta projection

Status: **DONE_WITH_CONCERNS.** The F32 GDN front now resolves both projection
matrices once and accumulates alpha and beta in one launch, on both the ordinary
and the verify path. Parity and memory checks pass and decode improves over the
Issue 56 medians, but both decode targets are still unmet, so later decode
stages remain. This is a performance stage; it does not complete the blocked
reference matrix or any Metal gate above.

Native head `6cd074c5693f6327f7db37d94558d1b2d60b6551` adds the paired kernel,
exported as patch 0075 `perf(ds4): pair F32 GDN alpha beta projections`; native
head `ab7907d05186dfeab684dd9ce369989a75aae311` adds the shape guard below,
exported as patch 0076 `fix(ds4): refuse wrap-capable paired GDN row lengths`.
Both patches carry `Upstream: not offered, fork only` or `Native-change:`, a
`Retire-when:` line, and `Carried-commits: none (authored here)`. The series is
76 patches. The downstream commits that carry this section ship the regenerated
series.

#### Implemented surface

`ds4_qwen4_gdn_f32.cuh` launches one 256-thread block per GDN value head and
accumulates alpha and beta for every row of that head in one kernel, so the
activation row is read once and the two-launch dense pair disappears on the
decode path. The vector path reads `float4` only when `K` and every participating
address are 16-byte aligned; otherwise a scalar path covers odd row lengths and
4-byte-offset views. Each row has independent accumulators, so a row produces the
same bytes whether it is launched alone or with seven verify rows.

`ds4_gpu_qwen4_gdn_alpha_beta_f32_tensor` validates both output tensors, the
activation tensor, both weight ranges, and the alignment of every offset and
pointer before resolving each weight once and launching exactly one kernel; it
returns 0 instead of retrying the old pair after a failed launch.
`ds4_qwen4_cuda.cuh` (ordinary front) and `ds4_qwen35_cuda.cuh` (verify front)
select it for `type == 0 && T <= 8` and keep the two-dense-product branch for
every other type or row count. No packing, Q8, tolerance, fallback, or accepted
row-cap behavior changed.

`ds4_qwen4_gdn_f32.h` carries the shape contract the entry consumes. The kernel
walks a row with a 32-bit index that advances one 1024-float vector step per
iteration, so a row length within one step of `UINT32_MAX` wrapped the index to a
low offset and repeated the accumulation. The tensor and weight byte ranges accept
such a shape (`T = Hv = 1` has a representable range), so the entry now refuses
that band: the last accepted row length is `4 294 966 272` and the three test
cases above it are refused. Every model row length is many orders of magnitude
smaller, the launch block size comes from the same constants, and the kernel body
is unchanged, so no accepted shape changes.

#### Correctness, memory, and portable gates

```bash
tools/ds4-cuda.sh make -C .ds4/tree CUDA_ARCH=sm_86 test-bonsai25-cuda
compute-sanitizer --tool memcheck --leak-check=no .ds4/tree/tests/test_bonsai25_cuda
```

The suite exits 0 (`all Bonsai 2.5 CUDA tests passed`) and memcheck reports
`ERROR SUMMARY: 0 errors` with exit 0. It compares direct paired projections for
`T=1,2,4,8`, `K=5120`, `Hv=48` against independent double-precision dots, adds an
odd `K=127`, `Hv=5`, `T=3` case with 4-byte-offset map, input, and output views,
checks an exactly-zero activation row, proves the two outputs are disjoint, and
checks guard bytes on both. The front case compares four verify rows byte-for-byte
with four one-row launches. Refusals cover null tensors, zero `T`/`K`/`Hv`,
`T=9`, short input and output storage, both truncated weight ranges, both
overflowing weight ranges, and the wrap-capable row lengths above. Mutating the
alpha reference to project through beta failed as intended
(`alpha[0] got 5715.01758 want 5660.12954`), and the pre-fix shape contract failed
the new wrap assertions (`GDN shape refused: row length one short of a wrapping
step`) before the bound was added.

The complete static gate is **not** green in this environment: the shared Python
3.14 hook environment raises `ImportError: cannot import name 'get_execUtor' from
'_opcode'`, so the Python `prek` hooks cannot run. Ruff check, Ruff format, ty,
ShellCheck, and actionlint pass, and the failure is unrelated to this C/CUDA/patch
change. `bash tests/ds4_tools_test.sh` passes (`50 passed, 0 failed`).

#### Exact live parity

Both modes ran the recorded five 24-token prompts against the pinned PTQ1_0
artifact on `NVIDIA GeForce RTX 3090`, `sm_86`, context 4096:

```bash
tools/ds4-cuda.sh env \
  BONSAI25_BACKEND=cuda \
  BONSAI25_DEVICE_NAME='NVIDIA GeForce RTX 3090' \
  BONSAI25_MTP_MODE=on BONSAI25_MTP_DRAFT_TOKENS=3 BONSAI25_MTP_P_MIN=0 \
  BONSAI25_MODEL=/tmp/PTQ-copy.gguf \
  BONSAI25_REFERENCE="$PWD/tests/e2e/bonsai25/reference.json" \
  .ds4/tree/tests/test_bonsai25_live
```

MTP off and on both exited 0: `5/5` prompts passed, `0` token mismatches, no
truncation, `generated_token_ids` equal to the 24-token references, and worst
deltas `0.079053` absolute and `0.057912` relative, unchanged from Task 1. The
MTP-on per-prompt counters are the corrected Task 1 deltas, so Task 2 changed
neither the counter semantics nor the JSON schema:

| Prompt | drafts_offered | verify_calls | verify_rows | max_rows | serial_calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| ordinary | 23 | 8 | 31 | 4 | 0 |
| xhigh | 20 | 7 | 27 | 4 | 0 |
| medium | 23 | 9 | 32 | 4 | 0 |
| native-tool | 18 | 6 | 24 | 4 | 0 |
| multi-turn | 20 | 7 | 27 | 4 | 0 |
| **Corpus total** | **104** | **37** | **141** | **4** | **0** |

MTP off reports zero for every counter. Every one of the twelve clean benchmark
repetitions reported the same `104/37/141/4/0` totals, so per-prompt counter
integrity holds under repeated runs. These live runs were taken on native
`6cd074c5`, before the shape guard; the guard only rejects row lengths at the top
of the 32-bit range, which no model shape can reach, and the CUDA suite above
re-proves the numerics on the final head.

#### Decode and prefill benchmark

One warmup plus five fresh measured executions per mode on the committed clean
native head, using the exact loop in the Issue 56 section above with
`bench-final-*` replaced by `task-2-bench-clean-*`. Rates are total prompt tokens
over total prefill time and total generated tokens over total decode time per
execution; there were no prompt-cache hits and no failed prompts.

| MTP | Decode tok/s, median (range) | Prefill tok/s, median | Issue 56 median | Delta | Prism target | Gap to target |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| off | **65.164** (65.027-65.409) | 846.41 | 61.08 | +4.08 (+6.7%) | 100.39 | 35.23 tok/s (35.1%) |
| on, three drafts | **114.745** (113.529-115.185) | 621.72 | 98.70 | +16.04 (+16.3%) | 176.71 | 61.97 tok/s (35.1%) |

Raw decode rates, measured runs 1-5 excluding the warmup: off `65.027, 65.409,
65.163, 65.073, 65.283`; on `114.743, 115.071, 113.529, 114.590, 115.185`. The
spread is under 0.6% of the median in both modes. **Both targets remain unmet**;
this is the first of the planned decode stages, so the shortfall is a stage
result, not an accepted end state.

#### Paired versus old projection profile

CUPTI trace of the `ordinary` prompt, MTP off, on the pre-task head
`814ea513` and on `6cd074c5`. Decode rows are the `gdn_prep` launches with
`grid_y == 1`; the two `matvec<0>` launches before each decode `conv` are the old
pair, and the single launch before it is the new paired kernel.

| Stage | Runs | Mean | Median | Total |
| --- | ---: | ---: | ---: | ---: |
| alpha (old `matvec<0>`) | 365 | 14.334 us | 14.368 us | 5.232 ms |
| beta (old `matvec<0>`) | 365 | 14.162 us | 14.272 us | 5.169 ms |
| **old pair** | 365 | **28.496 us** | **28.672 us** | **10.401 ms** |
| **new paired kernel** | 372 | **4.388 us** | **4.384 us** | **1.632 ms** |
| conv (old) | 365 | 3.268 us | 3.264 us | 1.193 ms |
| conv (new) | 372 | 3.293 us | 3.296 us | 1.225 ms |

The paired kernel is about `6.5x` faster per decode row than the two launches it
replaces and saves about `24.1 us` per row; `conv` is unchanged within noise. The
two traces cover slightly different generation lengths (365 versus 372 decode
rows), so the per-kernel means are the comparable figures, not the totals. The
full CSVs are local profiling artifacts under the scratch directory and are not
committed.

#### Open validation caveats

- **Static gate.** The `_opcode.get_execUtor` ImportError blocks the Python
  `prek` hooks for every commit in this series; lint, format, type, ShellCheck,
  and actionlint checks are green individually. This needs an environment fix and
  is not caused by this stage.
- **Adjacent suite.** `test-qwen4-cuda` still aborts at the pre-existing Q4_K
  multi-gemv mismatch (`type 12 rows 64 T=2`, `max|d| 4.322e-03`, relative
  `4.476e-03` at 44). The literal `test-qwen4-kernels` target named by the plan
  was waived by the controller because its GDN function is inside `__APPLE__` and
  the target is Darwin-only; production dispatch coverage lives in
  `test-bonsai25-cuda` instead. Neither was changed to make this stage pass.
- **Test cleanup.** The two new front tests keep their model maps allocated until
  process exit because a `cudaHostRegister`ed map has no public unbind; freeing
  one made a later unrelated `cudaMemcpy` fail under compute-sanitizer. This is a
  test-lifecycle limitation, not a production leak.
- **Front scope.** `gdn_prep` transforms alpha and beta in place, so the front test
  compares one-row against multi-row transformed values; the raw projections are
  covered by the direct pair test.
- **Artifact availability.** The pinned artifact
  `e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431` was in place
  for the live and benchmark runs above. During this evidence round
  `/tmp/PTQ-copy.gguf` hashed to `44126b007eba0ffb4925181612435626e7728aa194b8281ba6384236c6bdaa84`,
  which is no recorded packing target, so the harness refused to run and no
  further live claim is made from this worktree until the pinned file is restored.

### Decode-parity Task 3: PTQ1_0 planar finite output guards

Status: **DONE_WITH_CONCERNS.** The planar PTQ1_0 decode product now zeroes a
non-finite result in its own epilogue, so the separate sanitize launch is gone
from that branch and a captured planar decode graph holds two kernel nodes
instead of three.  Parity and memory checks pass and decode improves over the
Task 2 medians, but both decode targets are still unmet, so later decode stages
remain.  This is a performance stage; it does not complete the blocked reference
matrix or any Metal gate above.

Native head `aa71ef949bafd59871f09cea70c3cbd43978adc7` adds the guard, exported
as patch 0077 `perf(ds4): fuse PTQ planar finite output guards`.  The patch
carries `Upstream: not offered, fork only`, a `Native-change:` line, a
`Retire-when:` line, and `Carried-commits: none (authored here)`.  The series is
77 patches; patches 0001-0076 differ only in their `[PATCH n/77]` numbering.
The downstream commit that carries this section ships the regenerated series.

#### Implemented surface

`ds4_ptq1_pt_kernel` stores `isfinite(sum) ? sum : 0.0f` for each finished
element, after the established four-accumulator epilogue sum, so the stored value
is zero exactly when the removed sanitize pass would have zeroed it.
`ds4_mmq_dense_vec_impl` skips `ds4_mmq_sanitize_f32` only when the planar
PTQ1_0 branch was selected; every other type and the non-planar PTQ fallback keep
it.  Quantization, dot accumulation, the non-FFMA block association, pool
ownership, strides, dispatch, fallback, and the output layout are unchanged, and
the activation clear stays a separate memset node. (Superseded by patch `0072`:
the planar and fused captures now hold **2 kernels and 0 memsets**.)

#### Correctness, memory, and portable gates

```bash
tools/ds4-cuda.sh make -C .ds4/tree CUDA_ARCH=sm_86 test-cuda-q8-0-gemv test-bonsai25-cuda
tools/ds4-cuda.sh compute-sanitizer --tool memcheck --leak-check=no .ds4/tree/tests/test_cuda_q8_0_gemv
tools/ds4-cuda.sh compute-sanitizer --tool memcheck --leak-check=no .ds4/tree/tests/test_bonsai25_cuda
```

Both targets exit 0 and both memcheck runs report `ERROR SUMMARY: 0 errors` with
exit 0.  The MMQ test warms and captures `ds4_mmq_ptq1_0_dense_vec` for
`M=16384`, `K=1024`, `N=1..8`, counts kernel nodes apart from memset nodes, and
requires exactly **2 kernels and 1 memset**; its replay is finite and negative
for every element.  The same test pins the non-planar fallback (`M=2`,
`K=131072`, `N=8`) at **3 kernels**, so the sanitize launch is retained where the
planar tile does not apply.  The graph count failed at `3 kernels and 1 memsets,
want 2 and 1` before the fix and passes after it. (Patch `0072` later removes the
output clear; the current planar and fused captures require 2 kernels and 0
memsets.)

Through `ds4_gpu_bonsai25_ptq1_0_mm_tensor`, six columns of one `17 x 1024`
projection carry `+FLT_MAX`, `-FLT_MAX`, `+infinity`, `-infinity`, mixed NaN
payloads (quiet, signaling, both signs), and one benign Q8-exact column.  Every
poisoned column is exactly zero, the benign column matches its independent
double-precision Q8 reference, and the `0x5a` guard bytes around the output are
unchanged.  These finite-output assertions already passed through the old
sanitize launch; they are retained as regression coverage, not as the RED proof.
Dropping the epilogue guard fails them with `PTQ1_0 poisoned column 0 row 0
produced nan`, and restoring the sanitize launch fails the graph count again, so
both new contracts are non-vacuous.  The finite case runs last in the suite
because the PTQ graph case's sign-flip non-vacuity check depends on the shared
fixture RNG sequence.

The complete static gate is green in this environment (23 hooks, including the
`TypeGuard` ban that previously failed with `_opcode.get_execUtor`);
`bash tests/ds4_tools_test.sh` passes (`50 passed, 0 failed`) and
`devenv shell -- ds4-check --model qwen35` exits 0.

#### Exact live parity

Both modes ran the recorded five 24-token prompts against the pinned PTQ1_0
artifact at
`/mnt/external/bonsai25-reference/models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf`
(size 6 232 818 944, SHA-256
`e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431`, rechecked for
this stage) on `NVIDIA GeForce RTX 3090`, `sm_86`, context 4096.

All twelve clean runs (one warmup plus five measured per mode) passed 5/5
prompts with 0 token mismatches, no truncation, and `generated_token_ids` equal
to the 24-token references.  The worst deltas are `0.079053` absolute and
`0.057912` relative, unchanged from Tasks 1 and 2, so the guard moved no value.
MTP-on per-prompt counters are the corrected Task 1 deltas and repeat exactly in
every pass:

| Prompt | drafts_offered | verify_calls | verify_rows | max_rows | serial_calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| ordinary | 23 | 8 | 31 | 4 | 0 |
| xhigh | 20 | 7 | 27 | 4 | 0 |
| medium | 23 | 9 | 32 | 4 | 0 |
| native-tool | 18 | 6 | 24 | 4 | 0 |
| multi-turn | 20 | 7 | 27 | 4 | 0 |
| **Corpus total** | **104** | **37** | **141** | **4** | **0** |

MTP off reports zero for every counter.

#### Decode and prefill benchmark

One warmup plus five fresh measured executions per mode on the committed clean
native head, using the exact loop in the Issue 56 section with `bench-final-*`
replaced by `task-3-bench-*`.  Rates are total prompt tokens over total prefill
time and total generated tokens over total decode time per execution; there were
no prompt-cache hits and no failed prompts.

| MTP | Decode tok/s, median (range) | Prefill tok/s, median | Task 2 median | Delta | Prism target | Gap to target |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| off | **67.488** (63.482-67.977) | 848.08 | 65.164 | +2.32 (+3.6%) | 100.39 | 32.90 tok/s (32.8%) |
| on, three drafts | **117.050** (114.231-117.451) | 622.74 | 114.745 | +2.31 (+2.0%) | 176.71 | 59.66 tok/s (33.8%) |

Raw decode rates, measured runs 1-5 excluding the warmup: off `67.488, 63.945,
67.977, 63.482, 67.766`; on `117.050, 117.005, 114.231, 117.233, 117.451`.  The
MTP-off spread is bimodal (`63.5` and `67.5-68.0` clusters, 6.6% of the median),
wider than Task 2's 0.6%; the MTP-on spread is 2.8%.  **Both targets remain
unmet**; this is a stage result, not an accepted end state.

#### Removed sanitize launches

CUPTI trace of the `ordinary` prompt, MTP off, on the pre-task head `ab7907d0`
and on the final head `aa71ef94`.  A launch counts as the PTQ planar sanitize
when a `ds4_mmq_sanitize_f32_kernel` launch immediately follows a
`ds4_ptq1_pt_kernel` launch on the same stream.

| Stage | Runs (base) | Mean | Median | Total | Runs (final) |
| --- | ---: | ---: | ---: | ---: | ---: |
| PTQ planar sanitize (removed) | 3652 (3648 after a product) | 1.445 us | 1.472 us | 5.277 ms | **0** |
| PTQ planar product | 3649 | 19.914 us | 18.752 us | 72.668 ms | 4456 |
| planar Q8 quantization | 3649 | 1.402 us | 1.376 us | 5.116 ms | 4457 |

The final trace contains no sanitize launch at all, while the base trace pairs
one with 3648 of its 3649 products; the four remaining base sanitize launches
belong to other MMQ sites.  Product and quantization means are unchanged within
noise (`19.914` vs `19.636` us and `1.402` vs `1.474` us).  The two traces cover
different decode windows (437 versus 534 `gdn_prep` decode rows), so compare
per-kernel means, not totals.  Each decode row issues about 8.35 planar products,
so the removed launch saves roughly `12.1 us` per decode row.  The CSVs are
local profiling artifacts and are not committed.

#### Open validation caveats

- **Tracer shutdown.** Both traced runs wrote their complete CSV (20 164 kernels)
  and then aborted during CUPTI shutdown with exit 134.  The abort is identical
  on the pre-task and final heads and follows the completed dump, so it is a
  tracer-teardown artifact, not model parity: every clean benchmark and parity
  run above exited 0.  The profiling shell commands are recorded with that exit
  code, not as success.
- **Benchmark spread.** The MTP-off decode rate is bimodal across the five
  measured runs (63.5 versus 67.5-68.0 tok/s).  The median is reported, and the
  range is wider than Task 2's; no run was discarded.
- **Stage scope.** The guard removes one ~1.45 us launch per planar product.  It
  does not change the product itself, so the remaining gap to `100.39`/`176.71`
  tok/s is not addressed by this stage.

### Decode-parity Task 4: fused FWHT and planar Q8 production

Status: **DONE_WITH_CONCERNS.** The forward folded ternary projection now runs
the normalized 1024-value block transform and the planar Q8_1 production in one
shared-memory launch, so a captured decode graph holds two kernel nodes for the
stage instead of three.  Exact parity, memory checks, and the graph count pass,
and decode improves over the Task 3 medians in both modes.  Both decode targets
are still unmet and the measured three-draft host/idle time remains above the
12 ms threshold, so Task 5 (decode graphs) is justified; it was not started.
This is a performance stage and does not complete the blocked reference matrix
or any Metal gate above.

Native head `ca3b407d13807f96ae596edb02ca1c4ae286db62` fuses the stage, exported
as patch 0078 `perf(ds4): fuse Bonsai FWHT and planar Q8 production`.  The patch
carries `Upstream: not offered, fork only`, a `Native-change:` line, a
`Retire-when:` line, and `Carried-commits: none (authored here)`.  The series is
78 patches; patches 0001-0077 differ only in their `[PATCH n/78]` numbering.
The downstream commit that carries this section ships the regenerated series.

#### Implemented surface

`cuda/mmq/bonsai25_fwht.cuh` owns the transform block (1024 values), the
value-head source permutation, the explicit sign order, the forward/inverse
butterfly stages, and the `1/sqrt(1024)` forward normalization.  The standalone
`bonsai25_cuda::transform_block` kernel and the new fused
`ds4_mmq_ptq1_0_fwht_q8` kernel both call those helpers, so their arithmetic
cannot drift.  One CUDA block owns one transform block: it loads the values
through the permutation and the sign table, runs the butterfly in shared
memory, and encodes the established PTQ1_0 planar layout directly out of that
memory - eight 16-byte code planes and four half2 (scale, exact integer sum)
pairs per 128 values, 144 bytes per block.  The scale is `amax / 127` over each
32-value group, a zero group stores zero code, zero fp16 scale, and zero exact
sum, and the code is the nearest signed byte.  The transformed row never reaches
global memory.

`cuda/mmq/ds4_bonsai25_fwht.cu` validates the shape before any launch: 1..8
rows, a whole number of 1024-value transform blocks, one device grid tile, and a
complete permutation (all three zero disables it).  `ds4_mmq_ptq1_planar_product`
is now shared by the unfused PTQ1_0 entry and the fused entry, so the activation
clear stays one memset node and the zero-code, zero-scale, and fp16-scale
arithmetic is the same call in both paths.  `ds4_mmq_ptq1_0_dense_vec_fwht`
clears the output, launches the fused producer, launches that product, and does
not retry the unfused path after a fused launch failure. (Patch `0072` later
removes the output clear, so both captures now hold 2 kernels and 0 memsets.)

`ds4.c`'s `qwen4_graph_gemv` selects the fused tensor entry only for a forward
PTQ1_0 transform whose shape both the fused grid and the planar product accept
and only while `DS4_CUDA_MMQ` is enabled.  The support query answers before the
weight resolver registers model pages.  The inverse direction, block 128 or 256
rows, 1536/1152-value widths, more than eight rows, and MMQ off keep the
standalone transform plus the old product.  The production entry validates every
buffer, offset, overflow, and permutation before launching; the fused-only test
oracle `ds4_gpu_bonsai25_test_fwht_q8_tensor` exposes the planar buffer without
the product so the stored zero-group halves can be asserted directly.

`tests/qwen35_cuda_test.c` gains `q35_stage`, an anonymous-mapping staging
buffer for device-to-host reads.  A test arena registered read-only with the
driver could be returned to the heap and reused by `calloc`, which made a
device-to-host copy into it fail with "invalid argument"; read destinations now
come from the dedicated mapping.  No production code is involved.

#### Correctness, memory, and portable gates

```bash
tools/ds4-cuda.sh make -C .ds4/tree CUDA_ARCH=sm_86 \
  test-bonsai25-cuda test-cuda-q8-0-gemv test-bonsai25-host
tools/ds4-cuda.sh compute-sanitizer --tool memcheck --leak-check=no \
  .ds4/tree/tests/test_bonsai25_cuda
tools/ds4-cuda.sh compute-sanitizer --tool memcheck --leak-check=no \
  .ds4/tree/tests/test_cuda_q8_0_gemv
tools/ds4-cuda.sh compute-sanitizer --tool memcheck --leak-check=no \
  .ds4/tree/tests/test_qwen35_cuda_quant
```

All targets exit 0.  The three memcheck runs each report
`ERROR SUMMARY: 0 errors` and exit 0.  The Bonsai suite passes end to end, the
Qwen3.5 quant suite passes, and the host suite passes.

The suite drives the fused forward stage through the public tensor entries
against an independent double-precision reference for 1, 2, 4, and 8 rows of
1024 and 5120 values, each with 3- and 5-row ternary weights, three valid
value-head permutations (`32/16/2`, the model's `128/16/3` at width 6144, and
`80/16/4` at width 5120), a nonzero sign-table offset, an all-negative sign
table, a zero row, and poison rows carrying `+FLT_MAX`, `-FLT_MAX`, both
infinities, quiet/signaling NaNs, and mixed bit patterns.  Every case compares
the fused rows against the standalone transform plus product on the same inputs
and against the double reference; the reference performs its own double
transform, its own planar encode with integer codes and stored fp16 scales, and
the recorded ternary product, and never calls a production transform,
quantizer, or product.  The encode case compares the whole planar buffer
byte-for-byte with an encoder written in the test, pins every zero block's half2
scale and exact integer sum to zero, and shows that one flipped sign entry
changes the buffer and the rows.  The permutation cases read the permuted source
themselves and require the fused rows to differ from the unpermuted rows.

Support and refusal cases pin 1/2/8 rows of 1024, 1/8 rows of 5120, and 1 row of
6144 as supported; zero rows, nine rows, widths 128, 256, 1152, and 1536, and
blocks 0, 512, and 2048 are refused.  Seventeen entry calls - null destination,
input, sign table, or model map; zero or nine tokens; unsupported width, block,
or output rows; an offset or row length past the map; short destination, input,
or sign table; an overflowing row set; and partial or incomplete permutations -
all fail before a launch, with the guard bytes around the destination unchanged.

The MMQ suite warms and captures the fused entry for `M=16384`, `K=1024`,
`N=1..8` and counts **2 kernels (fused FWHT/Q8, PTQ product) and 1 memset**;
each replay is finite and byte-repeatable after a new activation, and the fused
rows differ from the untransformed product.  The unfused planar capture remains
2 kernels and 1 memset, and the non-planar fallback (`M=2`, `K=131072`, `N=8`)
remains 3 kernels.  Existing forward and inverse graph-transform cases continue
to pass on the standalone path. (Patch `0072` later removes the output clear;
the fused and unfused planar captures now hold 2 kernels and 0 memsets.)

Two mutations make the contract non-vacuous.  Flipping one expected activation
sign fails the fused forward with `differs by 5123.2 (scale 101165)`; changing
the reference's rounding rule fails a permutation case with `differs from the
reference by 1.11018 (scale 62.017)`.  Restoring each mutation returns the suite
to green (the final restored log is the one recorded here).

The complete static gate is green in this environment (23 hooks).  The qwen35
series export was regenerated from the clean native head with
`devenv shell -- ds4-export --force`.

#### Exact live parity

Both modes ran the recorded five 24-token prompts against the locally pinned
PTQ1_0 artifact
`/tmp/bonsai25-decode-parity-PTQ1_0.gguf` (size 6 232 818 944, SHA-256
`e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431`, rechecked
for this stage) on `NVIDIA GeForce RTX 3090`, `sm_86`, context 4096, MTP off and
on with three drafts.  An earlier `task-4-bench-*` batch was discarded as an
invalid external-artifact attempt and is not parsed as a measurement; the runs
below are the twelve `task-4-clean-bench-*` executions, one warmup plus five
measured per mode.

All twelve runs exited 0 and passed 5/5 prompts with 0 token mismatches, no
truncation, and `generated_token_ids` equal to the 24-token references.  The
worst deltas are `0.079053` absolute and `0.057912` relative, unchanged from
Tasks 1-3, so the fused stage moved no value.  MTP-on per-prompt counters are
the corrected Task 1 deltas and repeat exactly in every pass:

| Prompt | drafts_offered | verify_calls | verify_rows | max_rows | serial_calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| ordinary | 23 | 8 | 31 | 4 | 0 |
| xhigh | 20 | 7 | 27 | 4 | 0 |
| medium | 23 | 9 | 32 | 4 | 0 |
| native-tool | 18 | 6 | 24 | 4 | 0 |
| multi-turn | 20 | 7 | 27 | 4 | 0 |
| **Corpus total** | **104** | **37** | **141** | **4** | **0** |

MTP off reports zero for every counter.

#### Decode and prefill benchmark

One warmup plus five fresh measured executions per mode on the clean committed
head, using the exact loop in the Issue 56 section with `bench-final-*` replaced
by `task-4-clean-bench-*`.  Rates are total prompt tokens over total prefill
time and total generated tokens over total decode time per execution; there were
no prompt-cache hits and no failed prompts.

| MTP | Decode tok/s, median (range) | Prefill tok/s, median | Task 3 median | Delta | Prism target | Gap to target |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| off | **69.967** (69.152-70.751) | 847.13 | 67.488 | +2.48 (+3.7%) | 100.39 | 30.42 tok/s (30.3%) |
| on, three drafts | **119.178** (118.718-120.603) | 619.87 | 117.050 | +2.13 (+1.8%) | 176.71 | 57.53 tok/s (32.6%) |

Raw decode rates, measured runs 1-5 excluding the warmup: off `69.967, 69.152,
69.529, 70.751, 70.106`; on `118.718, 119.178, 120.192, 119.142, 120.603`.  The
MTP-off spread is 2.3% of the median and the MTP-on spread is 1.6%, much tighter
than Task 3's.  **Both targets remain unmet**; this is a stage result, not an
accepted end state.

#### Stage profile and Task 5 gate

CUPTI traces of the `ordinary` prompt on `NVIDIA GeForce RTX 3090`: the pre-task
head `aa71ef94` (MTP off, old transform + planar Q8) and the final head
`ca3b407d` (MTP off and three-draft MTP on, fused).  The trace marker wraps the
decode loop only; a 50 ms profiling-only arm delay lets the LD_PRELOAD monitor
poll before the loop, and the marker is removed after `decode_ms` so the CSV
stop time is the decode end.  The scratch instrumentation is not committed.

| Stage | Runs, base | Mean, base | Total, base | Runs, final | Mean, final | Total, final |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| transform block | 9246 | 3.666 us | 33.895 ms | 23 (other sites) | 3.978 us | 0.091 ms |
| planar Q8 production | 9223 | 1.467 us | 13.526 ms | 0 (fused) | - | - |
| fused FWHT + Q8 | 0 | - | - | 9223 | 4.114 us | 37.945 ms |
| PTQ planar product | 9223 | 19.893 us | 183.471 ms | 9223 | 19.799 us | 182.605 ms |

Per fused activation the producer falls from `5.133 us` (3.666 + 1.467) to
`4.114 us`, saving `1.019 us` (19.9%) and one launch/gap; over the 24-token
`ordinary` decode the producer total falls by `9.476 ms` (47.421 to 37.945 ms).
The product is unchanged within noise.  Decode wall time in the traced runs
falls from `365.9 ms` (old) to `351.1 ms` (fused); MTP-on trace decode is
`212.9 ms`.

Host/idle time is decode wall time minus the sum of all captured kernel
durations: `63.3 ms` on the old head (MTP off), `56.9 ms` on the final head
(MTP off), and **`33.5 ms` on the final head with three drafts**.  A gap remains
in both decode targets, and three-draft `ordinary` idle is above the **12 ms**
threshold, so **Task 5 is justified**.  It was not started, per the stage
boundary.

#### Open validation caveats

- **Dispatch coverage.** The fused entry's public shape, layout, old-path,
  permutation, non-finite, and refusal contracts are tested directly in the
  green `test-bonsai25-cuda` suite, and the MMQ suite pins the two-kernel graph.
  The `qwen4_graph_gemv` selection itself is a static `ds4.c` decision with no
  test hook, so its forward selection is proven by live parity and its fallback
  by the support-refusal contract plus the still-green standalone forward and
  inverse graph cases.  The literal Darwin-only `test-qwen4-kernels` target was
  waived for this stage; the old Qwen4 suite has an unrelated preserved Q4_K
  failure on Linux and was not migrated.
- **Tracer scope.** The traces are single runs with CUPTI overhead, so the
  per-kernel means and host/idle deltas are directional, not absolute timing.
  The first scratch pass omitted the marker removal; its partial CSVs and
  post-dump abort were discarded and are not reported.  The final traces used
  here exit 0.  The CSVs and scratch diff stay in ignored local storage and are
  not committed.
- **Benchmark history.** The discarded `task-4-bench-*` attempts are retained
  only as failed external-artifact records.  No run from that batch is used in
  any median or range above.
- **Stage scope.** The fusion removes one launch and one global round-trip per
  fused activation.  It does not change the product or the rest of the decode
  graph, so the remaining gap to `100.39`/`176.71` tok/s is not addressed here.

#### Fix round 1: wrapping permutation and fresh-activation replay

Review of Task 4 found two gaps.  **Critical:** all three permutation
validators multiplied the three `uint32_t` factors into a `uint64`.  Three
factors reach 2^96, so the product can wrap modulo 2^64 and equal the width
while the index it implies runs past the row.  For `K = 1024`,
`hd=4`, `nk=1073872904`, `rep=4294443040` multiplies to 2^64 + 1024, so the
product check accepted it; at output position 4 the kernel's 32-bit
`source_index` returned 524320 and read outside a 1024-value activation row.
**Important:** the fused graph-count replay re-uploaded nothing, so it proved
same-input repeatability, not that a long-lived capture reads fresh activations
or reuses its pool buffer.

The shared `ds4_bonsai25_fwht::permutation_covers` validator now divides stage
by stage (`width % hd`, then `rest % nk`, then `rest / nk == rep`), so every
intermediate is bounded by the width.  The public fused tensor entry, the
public standalone transform entry, and the low-level
`ds4_mmq_ptq1_0_fwht_q8` launcher all call it, and the double reference
(`tests/bonsai25_test.c`) divides its own `size_t` product the same way.  The
fused graph test now uploads a different activation after instantiation, takes
the eager result for that input, requires it to differ from the captured
result, and then requires the graph replay to equal the fresh eager result
bit-for-bit for N 1..8.

Safe RED was taken on the production predicate before any malformed launch
could run: with the product form, `tests/test_cuda_q8_0_gemv.cu:135`
(`CHECK(!permutation_covers(4, 1073872904, 4294443040, 1024))`) failed with
exit 1 and never reached a kernel.  After the division form it passes, and the
suite then requires the exact triple to be refused through the real public
entries with their guards intact: the fused `..._ptq1_0_fwht_mm_tensor`
(guarded destination unmodified), `..._transform_rows_tensor`, and the fused
Q8 producer oracle.

No live parity or benchmark rerun was needed: valid permutation triples and the
emitted fused arithmetic are unchanged, so the five-prompt parity
(12/12 runs, 0 mismatches, worst absolute/relative `0.079053`/`0.057912`) and
the measured medians above still describe this head.  The basis is the
unchanged valid-triple path, not a new live measurement.

Follow-up native commit `28dbcc2832b02517b193be857e0edbdb52e0c207` carries
`fix(ds4): reject wrapping Bonsai permutations and replay fresh activations`
with the same four provenance trailers.  It is exported as patch 0079 and the
series is 79 patches; patches 0001-0078 differ only in their `[PATCH n/79]`
numbering.

Exact fix-round commands and results:

```bash
tools/ds4-cuda.sh make -C .ds4/tree CUDA_ARCH=sm_86 test-cuda-q8-0-gemv test-bonsai25-cuda   # 0, both suites pass
tools/ds4-cuda.sh compute-sanitizer --tool memcheck --leak-check=no .ds4/tree/tests/test_bonsai25_cuda   # 0, ERROR SUMMARY: 0 errors
tools/ds4-cuda.sh compute-sanitizer --tool memcheck --leak-check=no .ds4/tree/tests/test_cuda_q8_0_gemv   # 0, ERROR SUMMARY: 0 errors
tools/ds4-cuda.sh make -C .ds4/tree CUDA_ARCH=sm_86 test-bonsai25-host                     # 0
uv run --frozen prek run --all-files --show-diff-on-failure                                 # 0, 23 hooks passed
devenv shell -- ds4-check --model qwen35                                                    # 0
devenv shell -- ds4-export --force                                                          # 0, 42-patch series
```

The RED log is `task-4-fix1-red.log`; the GREEN build/run, both memcheck logs,
the host log, the static-gate log, `ds4-check`, and the export log are kept with
the stage scratch and referenced from the worker report.

### Decode-parity Task 5: static Qwen3.5 GDN decode graphs

Status: **DONE_WITH_CONCERNS.** The Qwen3.5 GDN layer now captures its
position-independent front, scan and output norm as a CUDA decode graph when
its shape, fused-front selection and write-back mode are stable.  MTP-off
decode improves over Task 4, host/idle falls by 9.6 ms, and the graph count,
parity, memcheck and interaction suites pass.  **Both final decode targets
remain unmet**, and the three-draft host/idle time remains far above the 12 ms
threshold, so this is a stage result for an author decision and Task 6 was not
started.

The Stage 5 capture head `51a6e318aa24471bf4b3896e547295359e44dd9a` is exported
as patch 0080 `perf(ds4): capture Bonsai GDN decode islands`.  Review fix 1
adds native head `ae36743011ece388c66a11659deb047498d0a3fe`, exported as patch
0081 `fix(ds4): refuse decode graphs under verify modes`.  Both patches carry
`Upstream: not offered, fork only`, a `Native-change:` line, a `Retire-when:`
line, and `Carried-commits: none (authored here)`.  The series is 81 patches;
patches 0001-0080 differ only in their `[PATCH n/81]` numbering, and 0081 adds
the verify-mode eligibility guard and its production-boundary gate.  The
downstream commit that carries this section ships the regenerated series.

#### Implemented surface

`ds4.c`'s layer body is now `qwen4_graph_linear_encode`, unchanged arithmetic
for the paired QKV/gate projection, the fused conv/alpha/beta front, the scan,
the Qwen3.5 output norm and the output projection.  `qwen4_graph_linear` wraps
that body in the existing decode-graph state machine only when all of these
hold: the model is Qwen3.5, `1 <= T <= 8`, `qwen4_graph_fused(g, T)` selected
the fused front, neither scan snapshot flag is set, the call is not the
verify/no-write-back path, and the forward's verify kernel mode is OFF.  The
key uses
`35u | (T << 8) | (no_write_back << 16)` plus the graph's stable activation,
qkv, scan-output and block buffers, so a different shape, layer or forward
cannot replay.  The warm and capture passes run the same encoder, a replay
skips it, and a refused or failed capture is aborted, retired and this call's
layer encoded eagerly again because a capture executes no work.  Verify keeps
its row-saving path and is never captured.  `qwen4_graph_free` calls
`ds4_gpu_decode_graphs_invalidate()` before releasing the graph's buffers, like
`metal_graph_free` and `ds41_graph_free`.

`tests/test_bonsai25_cuda.c` gains a six-round GDN graph fixture using the
public front, scan and output-norm entries.  It changes `mixed`, qkv and gate
inputs between rounds; compares qkv, alpha, beta, output, recurrent state and
conv history byte-for-byte against eager executions from the same history and
state; checks the guard bytes around all four guarded outputs; repeats round 2
from its exact pre-scan state so round 4 can mutate conv/alpha/beta/norm weights
and require the replay to change only when it reads the live model map; aborts a
capture with a short weight range, requires the eager retry, requires the dead
entry not to replay, and captures again after invalidation.  With
`DS4_CUDA_DECODE_GRAPHS=0`, the same suite requires `begin` to report
unsupported and the eager path to produce the same bytes.

#### Correctness, memory, and interaction gates

```bash
tools/ds4-cuda.sh make -C .ds4/tree CUDA_ARCH=sm_86 \
  tests/test_bonsai25_cuda tests/test_bonsai25_live                     # 0
.ds4/tree/tests/test_bonsai25_cuda                                      # 0, six-round fixture passes
DS4_CUDA_DECODE_GRAPHS=0 .ds4/tree/tests/test_bonsai25_cuda             # 0, opt-out eager passes
tools/ds4-cuda.sh compute-sanitizer --tool memcheck --leak-check=no \
  .ds4/tree/tests/test_bonsai25_cuda                                    # 0, ERROR SUMMARY: 0 errors
tools/ds4-cuda.sh make -C .ds4/tree CUDA_ARCH=sm_86 \
  test-qwen35-cuda-quant test-qwen35-cuda-recurrent \
  test-qwen35-cuda-attention test-qwen35-host test-qwen35-oracle        # 0, all suites pass
uv run --frozen prek run --all-files --show-diff-on-failure             # 0, 23 hooks passed
devenv shell -- ds4-check --model qwen35                                # 0
devenv shell -- ds4-export --force                                      # 0, 44-patch series
```

The six-round fixture reports `capture and replay` in the default run and
`opt-out eager` with `DS4_CUDA_DECODE_GRAPHS=0`.  It first runs as a generic
decode-graph contract, so the live capture line below, not the fixture alone,
is the production RED/GREEN evidence.

Review fix 1 adds the production-boundary target and focused memcheck:

```bash
DS4_QWEN35_MODEL=/tmp/bonsai25-decode-parity-PTQ1_0.gguf \
  tools/ds4-cuda.sh make -C .ds4/tree CUDA_ARCH=sm_86 \
  test-qwen35-verify-graph-live                                      # 0
tools/ds4-cuda.sh compute-sanitizer --tool memcheck --leak-check=no \
  .ds4/tree/tests/test_qwen35_verify_graph_live \
  /tmp/bonsai25-decode-parity-PTQ1_0.gguf                            # 0, ERROR SUMMARY: 0 errors
```

#### Verify-mode eligibility fix and production RED/GREEN

The original predicate checked the no-write-back variant only indirectly by
returning before the capture path, but omitted `qwen35_verify_now`.  An ordinary
write-back forward under `DS4_QWEN35_VERIFY_T1=mma` (or
`DS4_QWEN35_VERIFY=mma`) could therefore hit a key captured in OFF mode and
replay projection kernels selected for the other mode.  The fix requires
`g->qwen35_verify_now == DS4_QWEN35_VERIFY_OFF`; the binding variant
`35u | (T << 8) | (no_write_back << 16)` is unchanged and no key field was
added.  The no-write-back row-saving path remains ahead of the check.

The new gate in `tests/test_qwen35_verify_graph_live.c` drives only the public
engine/session APIs.  It syncs a long prompt, saves one snapshot, warms and
captures the GDN islands under default OFF, then restores the same snapshot and
sets the existing per-call `DS4_QWEN35_VERIFY_T1=mma` control for the same key.
It requires the MMA ordinary write-back eval to capture nothing and replay
nothing, then clears the control and requires the original OFF graph to replay.
Logits at the restored snapshot are compared bit-for-bit between the default,
MMA and replay phases.  This is a production boundary, not a test-only seam:
the mode switch is the diagnostic environment variable the forward already
reads per call.

RED on parent `51a6e318` before the guard (the diagnostic replay line was added
first; it changes no graph state or kernel selection):

```
default warm captures=0 replays=0
default capture captures=48 replays=0
mma ordinary write-back captures=0 replays=48
default replay captures=0 replays=48
MMA ordinary write-back used a decode graph (captures=0 replays=48)
exit 1
```

GREEN on native head `ae367430`:

```
default warm captures=0 replays=0
default capture captures=48 replays=0
mma ordinary write-back captures=0 replays=0
default replay captures=0 replays=48
{"default_warm_captures":0,"default_capture_captures":48,
 "mma_captures":0,"mma_replays":0,
 "default_replay_captures":0,"default_replay_replays":48,
 "logits_bitwise":true,"pass":true}
exit 0
```

The Bonsai six-round fixture still passes in both graph modes, and the existing
live harness still shows 48 default captures and 1008 default replays on the
`ordinary` prompt with exact reference tokens.  An MTP-on single-prompt smoke
(`BONSAI25_MTP_MODE=on`, three drafts, `p_min=0`) passes with its unchanged
counters (23 offered, 8 verify calls, 31 verify rows, 4 max rows, 0 serial
fallbacks) and zero graph captures, so the verify/no-write-back path is
preserved.  No benchmark is rerun: the guard only refuses ineligible
non-OFF forwards and the eligible OFF graph body is unchanged, so the Task 5
throughput and idle measurements remain the source of record and no fresh
performance claim is made.

#### Live capture gate

Pre-dispatch production RED on the Task 4 head with `DS4_CUDA_DECODE_GRAPH_LOG=1`
and default graphs: the `ordinary` prompt passed and the log contained **0**
`decode graph captured` lines.  After the fix the same run passes and reports
**48** lines, all `island=0`, for the GDN layer indices `0,1,2,4,5,...` that
`ds4_qwen4_layer_is_linear` selects.  With `DS4_CUDA_DECODE_GRAPHS=0` the log
reports the disabled notice and **0** captures, and the same prompt still passes.

#### Exact live parity

All 24 benchmark executions (four arms, one warmup plus five measured) ran the
five recorded 24-token prompts against the pinned PTQ1_0 artifact
`/tmp/bonsai25-decode-parity-PTQ1_0.gguf` (size 6 232 818 944, SHA-256
`e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431`) on
`NVIDIA GeForce RTX 3090`, `sm_86`, context 4096, MTP off and on with three
drafts.  Every execution exited 0 and passed 5/5 prompts with 0 token
mismatches, no truncation, exact reference token ids, and the unchanged worst
deltas `0.079053` absolute and `0.057912` relative.  The harness has no prompt
cache path; each execution reports its own prefill and decode times.

MTP-on per-prompt counters repeat exactly in every enabled and disabled pass and
match the Task 1 table:

| Prompt | drafts_offered | verify_calls | verify_rows | max_rows | serial_calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| ordinary | 23 | 8 | 31 | 4 | 0 |
| xhigh | 20 | 7 | 27 | 4 | 0 |
| medium | 23 | 9 | 32 | 4 | 0 |
| native-tool | 18 | 6 | 24 | 4 | 0 |
| multi-turn | 20 | 7 | 27 | 4 | 0 |
| **Corpus total** | **104** | **37** | **141** | **4** | **0** |

MTP off reports zero for every counter.  Enabling graphs changes no token id,
log-probability delta or counter in either mode.

#### Decode and prefill benchmark

One warmup plus five fresh measured executions per arm on the same source that
became native head `51a6e318`, using the Issue 56 loop with the
`task-5-graph-on-bench-*` / `task-5-graph-off-bench-*` prefixes.  Rates are
total prompt tokens over total prefill time and total generated tokens over
total decode time per execution.

| MTP | Graphs | Decode tok/s, median (range) | Prefill tok/s, median | Task 4 median | Delta |
| --- | --- | ---: | ---: | ---: | ---: |
| off | enabled | **73.390** (73.166-73.502) | 856.98 | 69.967 | +3.42 (+4.9%) |
| off | disabled | **70.897** (70.826-71.098) | 858.20 | 69.967 | +0.93 (+1.3%) |
| on, three drafts | enabled | **120.797** (113.572-121.126) | 632.20 | 119.178 | +1.62 (+1.4%) |
| on, three drafts | disabled | **120.834** (120.676-121.335) | 629.17 | 119.178 | +1.66 (+1.4%) |

Raw MTP-off graph-enabled decode rates, measured runs 1-5 excluding the warmup:
`73.354, 73.390, 73.166, 73.502, 73.421`.  Raw graph-disabled rates:
`71.098, 70.897, 70.884, 70.826, 70.901`.  Raw MTP-on graph-enabled rates:
`121.126, 120.797, 120.907, 120.652, 113.572`; graph-disabled:
`120.724, 120.834, 121.298, 121.335, 120.676`.

The MTP-on enabled arm captured **0** islands and is therefore a control: the
three-draft decode dispatches its target rows through the verify/no-write-back
path, which the brief excludes, so both arms execute the same eager path.  The
MTP-off graph-enabled median is 3.5% above the disabled arm and 4.9% above Task
4; the final targets remain far away.

| MTP | Graphs enabled median | Prism target | Gap to target |
| --- | ---: | ---: | ---: |
| off | 73.390 | 100.39 | 27.00 tok/s (26.9%) |
| on, three drafts | 120.797 | 176.71 | 55.91 tok/s (31.6%) |

**Both final decode targets remain unmet after Task 5.**  This section does not
start another optimization stage.

#### CPU-idle profile

CUPTI traces of the `ordinary` prompt on `NVIDIA GeForce RTX 3090` used the
uncommitted live-harness marker from Task 4: a 50 ms profiling-only arm delay
before `t_decode0`, marker creation at decode start and removal after
`decode_ms`, so the CSV stop time is the decode end.  Both trace runs exited 0
and wrote their CSVs.  Host/idle is decode wall time minus the sum of captured
kernel durations.

| MTP | Kernels | Kernel total | Decode wall | Host/idle | Task 4 host/idle |
| --- | ---: | ---: | ---: | ---: | ---: |
| off | 32476 | 289.801 ms | 337.1 ms | **47.299 ms** | 56.922 ms |
| on, three drafts | 12544 | 179.472 ms | 211.9 ms | **32.428 ms** | 33.501 ms |

MTP-off host/idle falls by 9.623 ms (16.9%), consistent with one graph launch
replacing the per-layer host encode.  Three-draft decode captures no eligible
islands, so its host/idle is effectively unchanged and remains above the 12 ms
threshold.  The scratch instrumentation and trace artifacts are not committed.

#### Open validation caveats

- **MTP-on scope.** The three-draft target never issues an eligible
  write-back GDN forward in this harness, so the enabled A/B arm measures the
  eager path.  The fix also refuses ordinary short forwards there because
  MTP-on sets their verify kernel mode to MMA, which the brief excludes.  The
  graph benefit is confined to MTP-off decode in this stage.
- **Single-trace idle.** The CUPTI runs are single traces with profiler
  overhead; the 9.6 ms idle reduction is directional, not an absolute timing
  guarantee.
- **Residual gap.** Both decode targets remain unmet, and the three-draft
  host/idle time is still 20.4 ms above the 12 ms threshold.  Task 5 completes
  the qualified graph stage and stops for an author decision rather than
  claiming the performance goal or adding another stage.

### Bonsai Q4_0 MMVQ stage: production dispatch, live parity, three-draft throughput

Status: **DONE_WITH_CONCERNS.**  The Bonsai Q4_0 projections now dispatch to the
vendored Q4_0/Q8_1 MMVQ dense-vector product through the real
`qwen4_graph_gemv` path, five complete per-prompt CUPTI sessions show those
launches and no generic `qwen4_cuda::matvec`/`matvec_rows` work at all, and all
live parity checks are exact.  In the like-for-like 30-round decode window the
Q4_0 product time falls from `33.559 ms` to `9.072 ms` (**-24.487 ms, -72.97 %**,
single-trace CUPTI, directional) for `+0.738 ms` of new auxiliary kernels, which
leaves the Q4_0 line `2.311 ms` behind PrismML in the stage's measured basis
instead of `26.799 ms`.  The three-draft decode median rises **13.2 %** to
`136.783 tok/s`, but **both PrismML targets remain unmet** (`100.39` and
`176.71 tok/s`) and the MTP-off median is unchanged within noise.  This stage is
an evidence result for an author decision; no FWHT work was started.

Native head `937907042af9643ef64a3906c333750009d24779`
(`perf(ds4): route Bonsai Q4_0 through MMVQ`), exported as downstream
`fcc212c83141ad791fafc6918aabae7c6d460e5d`
(`perf(ds4): export Bonsai Q4_0 MMVQ products`), which regenerates the series as
82 patches and adds
`patches/qwen35/0082-perf-ds4-route-Bonsai-Q4_0-through-MMVQ.patch`.  The
validation base for this stage is downstream
`ff9556b11878cf4814d7c6eb0a3261bfe90fde12`.  The native commit carries
`Upstream: not offered, fork only`, `Native-change:`, `Retire-when:` and
`Carried-commits: none (authored here)`.

#### Implemented surface

`ds4_mmq_q4_0_dense_vec` instantiates the existing
`ds4_mmq_dense_vec_impl` for `GGML_TYPE_Q4_0` beside its Q8_0 and PTQ1_0
neighbours, so it reuses the module's Q8_1 producer, scratch, `mul_mat_vec_q`
dispatch, output clear and finite-output sanitizer unchanged.
`ds4_gpu_bonsai25_q4_0_mm_supported(n_tokens, in_dim)` launches nothing and
reports `1 <= n_tokens <= 8`, `0 < in_dim <= INT_MAX`, `in_dim % 256 == 0` and
the pre-existing `DS4_CUDA_MMQ` switch.  `ds4_gpu_bonsai25_q4_0_mm_tensor`
validates every pointer, view size, Q4_0 row size and the complete weight range
in `uint64_t`, then resolves the rows through the model map and calls the product
once on the decode stream; a refused or failed attempt returns `0` and is never
retried over the same output.  `qwen4_graph_gemv` selects the entry only for a
Bonsai graph, a `DS4_TENSOR_Q4_0` weight with no folded transform and a shape the
support query accepts, and returns `false` with one narrow diagnostic instead of
falling back.  Prefill, `T > 8`, `K % 256 != 0`, other weight types, other model
families, `DS4_CUDA_MMQ=0`, graph keys and verify modes keep their previous path.

#### Independent numerical, fallback, mutation, guard and memory gates

`tests/test_bonsai25_cuda.c` pins the new entry against a host oracle that packs
Q4_0 rows and applies the Q8_1 group contract itself (`amax/127` codes, an fp16
stored scale, and the stored `half2`'s exact float group sum that the vector dot
subtracts eight times), over `K ∈ {5120, 10240}`, `M ∈ {5, 67}` and
`T ∈ {1, 2, 3, 4, 5, 8}`.  It covers an all-zero group, signed values, exact
half-way rounding inputs, 16 guard floats on each side of every output, a
repeated call after a changed Q8_1 code (affected rows must move, the untouched
token's rows stay bit-identical), `DS4_CUDA_MMQ=0` withdrawing the query and
refusing before a launch, the generic FP32 product at its established bounds,
and refusal without a write for `T=0`, `T=9`, `K=0`, `M=0`, the unaligned width
`K=96`, a one-byte-short weight map, one-float-short views and null
pointers/map.  The oracle models the unchanged MMVQ arithmetic
(`d_w * (d_a * raw_dot - 8 * sum_x)`) rather than the simplified
`d_w * d_a * Σ(q-8) · q8` form, because the activation quantization residual on
the `-8` offset is 0.8 % at `K=5120/M=5/T=1`; the stage's binding behavioral
gate is the live pinned-reference parity below.

Re-run on the same native head for this stage:

```bash
tools/ds4-cuda.sh make -C .ds4/tree CUDA_ARCH=sm_86 tests/test_bonsai25_cuda   # 0
.ds4/tree/tests/test_bonsai25_cuda                                            # 0, all Bonsai 2.5 CUDA tests pass
tools/ds4-cuda.sh compute-sanitizer --tool memcheck \
  .ds4/tree/tests/test_bonsai25_cuda                                          # 0, ERROR SUMMARY: 0 errors
```

The RED/GREEN pair, the related Bonsai and Qwen3.5 native suites, `ds4-check`
and the full static gate were recorded on the same native head in the stage
workspace: `q4-mmvq-red.log` (undefined references to the two new entries),
`q4-mmvq-green.log`, `native-suites-postcommit.log`, `ds4-check.log`,
`static-gate.log`.  This stage's re-runs are `q4-mmvq-rebuild-tests.log`,
`q4-mmvq-memcheck-task2.log` and `static-gate-task2.log` (23 hooks passed).

#### Live parity and dispatch

The pinned artifact is `/tmp/bonsai25-decode-parity-PTQ1_0.gguf`, size
`6232818944` bytes, SHA-256
`e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431`, on
`NVIDIA GeForce RTX 3090`, `sm_86`, context 4096, three drafts, `p_min = 0`.
Seventeen live executions (three smoke, one traced per mode, twelve benchmark)
each exited 0 and reported **5/5 prompts passed, 0 token mismatches, no
truncation**, worst delta `0.079053` absolute and `0.057912` relative, and the
unchanged counters `104 drafts_offered / 37 verify_calls / 141 verify_rows /
4 max_rows / 0 serial_calls` in every MTP-on run (all zero with MTP off).  No
unexpected serial fallback occurred in any run.  The five complete per-prompt
traced runs of the next section bring the record to 22 harness executions plus
one tracer-shutdown reproduction, 95 prompt results, every one passing with zero
mismatches, no truncation, the same pinned SHA and no serial fallback
(`q4-mmvq-jsonl-check.txt`).

| Run | Graphs | MTP | Result | Graph log |
| --- | --- | --- | --- | --- |
| `q4-mmvq-smoke-off` | default | off | 5/5, 0 mismatches | 48 captures, 5424 replays |
| `q4-mmvq-smoke-on` | default | 3 drafts | 5/5, 0 mismatches | 0 captures, 0 replays |
| `q4-mmvq-smoke-on-nographs` | `DS4_CUDA_DECODE_GRAPHS=0` | 3 drafts | 5/5, 0 mismatches | 0 captures, 0 replays; only the backend diagnostics line |

Every prompt's selected and generated token ids are identical across the three
smoke runs, so graphs-on and graphs-off three-draft decode agree exactly; the
three-draft arm captures no eligible island (the verify/no-write-back path is
excluded), which is why its two arms agree on every counter as well.

#### CUPTI kernel groups

Dispatch evidence is **five complete per-prompt CUPTI sessions**, one process
per prompt, because the checked-in harness carries no profiling marker and no
single dump can cover the five-prompt loop (see the tracer limitation below).
Each process arms the tracer before the harness is exec'd and disarms shortly
after the harness prints its own per-prompt result line, so one process yields
exactly one arm/disarm session, one complete CSV, and one prompt result, with no
unobserved interval inside the prompt.  Kernel names are mangled in the CSVs and
were demangled with `c++filt`.

| Prompt | Kernels | Captured span | Prompt tokens | Prefill | Decode | Verify calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ordinary` | 16 308 | 457.169 ms | 64 | 252.6 ms | 191.4 ms | 8 |
| `xhigh` | 14 771 | 461.013 ms | 86 | 278.0 ms | 169.9 ms | 7 |
| `medium` | 17 750 | 460.375 ms | 48 | 245.0 ms | 201.7 ms | 9 |
| `native-tool` | 14 034 | 687.411 ms | 318 | 498.0 ms | 176.3 ms | 6 |
| `multi-turn` | 14 804 | 460.782 ms | 88 | 276.7 ms | 171.1 ms | 7 |

The per-prompt MTP counters sum to exactly the full-loop totals of the smoke and
benchmark runs (`104 drafts_offered / 37 verify_calls / 141 verify_rows /
4 max_rows / 0 serial_calls`).  That is counter equivalence, not literal kernel
identity: each process repeats process startup and model initialization, so the
five captures are five complete per-prompt captures of the same prompt workloads
with identical MTP counters.

Coverage was checked against the wall clock, because CUPTI reports the host
epoch clock on this system.  In every prompt the control file exists
`20.47-21.49 s` before the first captured kernel (the model load happens in
between), the last captured kernel ends `2.18-5.88 ms` before the harness
printed the prompt's passing result, the disarm follows that line by
`109.4-110.0 ms`, and the process lives a further `326.2-412.2 ms` before
exiting.  Nothing can start before the arm, and nothing is still running at the
disarm, so no kernel of any prompt can be missing from its CSV — unlike the
earlier three-segment timeline, which had two unobserved gaps and is now
supplementary only.

Union of the five sessions: **77 667 kernels**, 44 distinct demangled names.
Shares are of the `1389.203 ms` captured kernel time and include each prompt's
prefill.

| Group | Launches | Total | Share |
| --- | ---: | ---: | ---: |
| PTQ1_0 product (`ds4_ptq1_pt_kernel` 14 946, `mul_mat_q<(ggml_type)143>` 2 000, `mul_mat_q_stream_k_fixup` 1 632) | 18 578 | 708.042 ms | 50.97 % |
| GDN/conv (`gdn_prep`, `gdn_scan`, `gdn_out`, `conv`, `conv_verify`, `gdn_hist_commit`, `gdn_alpha_beta`) | 13 392 | 169.661 ms | 12.21 % |
| **Q4_0 MMVQ `mul_mat_vec_q<(ggml_type)2, …>`** | **1 704** | **126.843 ms** | **9.13 %** |
| other (`transform_block` 2 255, `add_kernel` 5 802, `swiglu` 2 901, `mtp_stage_rows` 213, cuBLAS 960, `indexer_top1` 104) | 12 235 | 111.580 ms | 8.03 % |
| attention (`attention<256>` 805, `attn_prep` 885, `attention_group` 80, `attn_merge` 16) | 1 786 | 108.205 ms | 7.79 % |
| RMSNorm | 5 948 | 62.266 ms | 4.48 % |
| FWHT/Q8 producer `fwht_q8_kernel` | 14 946 | 61.947 ms | 4.46 % |
| output clear/sanitize (`ds4_mmq_sanitize_f32_kernel` 3 704, `fill_f32` 1 670) | 5 374 | 26.812 ms | 1.93 % |
| Q8_1 producers (`quantize_q8_1<false>` 1 704, `quantize_mmq_q8_1` 2 000) | 3 704 | 13.847 ms | 1.00 % |
| **generic `qwen4_cuda::matvec` / `matvec_rows`** | **0** | **0 ms** | **0 %** |

`mul_mat_vec_q<(ggml_type)2, …>` is the Q4_0 instantiation the new
`ds4_mmq_q4_0_dense_vec` dispatches.  Its second template argument is the
existing switch's destination-column case and equals the number of rows in the
pass exactly (cases 1-8, `cuda/mmq/mmvq.cu:817-897`), so the union splits into
`ncols_dst` 1 (856), 2 (72), 3 (168), 6 (16) and 8 (592).  Those `1 704`
launches are exactly `8 × 213`: the checkpoint's eight Q4_0 products times 213
dispatch rounds, `8 × {38, 37, 36, 64, 38}` per prompt.  The 6- and 8-column
launches (`16 + 592 = 608`) are the draft-head catch-up chunks the prefill
forward launches, and the 1-3 column launches (`856 + 72 + 168 = 1 096`) are the
timed decode rounds; both are separated below.  The chain is closed by counts
that match launch for launch: `quantize_q8_1<false>` is `1 704` (one Q8_1
producer per Q4_0 MMVQ launch), `ds4_mmq_sanitize_f32_kernel` is
`3 704 = 1 704 + 2 000` (one output sanitizer per vector-product launch, MMVQ
plus the prefill PTQ1_0 MMQ launches), and `quantize_mmq_q8_1` is `2 000` (one
per prefill MMQ launch).  No generic `matvec` or `matvec_rows` kernel exists
anywhere in the union, so the previous `matvec<2>`/`matvec_rows<2>` path no
longer serves any supported Bonsai product, in prefill or in decode.

The checkpoint explains where those products live: it declares
`qwen35.block_count = 65` with `qwen35.nextn_predict_layers = 1`, and its only
Q4_0 tensors are the eight in `blk.64` (`attn_q`, `attn_k`, `attn_v`,
`attn_output`, `ffn_gate`, `ffn_up`, `ffn_down`, `nextn.eh_proj`); the other 402
quantized tensors are PTQ1_0 and 456 are F32 (`q4-mmvq-gguf-types.txt`).  The
Q4_0 MMVQ work therefore exists only in the MTP draft block, which is why the
MTP-off median cannot move and why the MTP-on median does.

Splitting each prompt at the end of its last target-prefill
`mul_mat_q<(ggml_type)143>` launch yields a **post-prefill** window, not the
harness's timed decode.  With MTP on, the prefill forward ends by launching the
draft-head catch-up (`builtin_mtp_catch_up_rows`, `ds4.c`), which walks the
prompt through the nextn block in `DS4_BUILTIN_MTP_ROWS = 8`-row chunks and
therefore costs `8 × ceil(prompt_tokens / 8)` Q4_0 launches: 64, 88, 48, 320 and
88 for the five prompts, the trailing partial chunk explaining the 6-column
launches.  Everything after that catch-up is the harness's timed decode, and
`q4-mmvq-trace-aggregate.py` derives the boundary as "the first post-prefill
Q4_0 launch narrower than `max_rows + 1` columns", checks that the wider chunks
form a leading block, and checks the resulting span against the harness's own
`decode_ms`:

| Prompt | Tokens | Catch-up launches | Catch-up | Decode Q4_0 launches | Decode Q4_0 | Decode span | `decode_ms` | Diff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ordinary` | 64 | 64 | 8.922 ms | 240 | 9.071514 ms | 191.192 ms | 191.4 ms | -0.208 ms |
| `xhigh` | 86 | 88 | 11.990 ms | 208 | 8.090913 ms | 169.721 ms | 169.9 ms | -0.179 ms |
| `medium` | 48 | 48 | 6.687 ms | 240 | 9.120801 ms | 201.501 ms | 201.7 ms | -0.199 ms |
| `native-tool` | 318 | 320 | 44.801 ms | 192 | 7.603929 ms | 176.104 ms | 176.3 ms | -0.196 ms |
| `multi-turn` | 88 | 88 | 12.295 ms | 216 | 8.260676 ms | 170.951 ms | 171.1 ms | -0.149 ms |

The traced span counts from the first decode Q4_0 launch.  The harness's timer
starts `0.149-0.208 ms` earlier, on its host-side `argmax` anchor, and the last
captured kernel ends `0.005-0.006 ms` before the timer stops, so the traced
window lies wholly inside the timed one.

**Post-prefill coverage** (includes the draft-head catch-up and each prompt's
whole recorded tail): `1189.972 ms` of span and `851.158 ms` of kernel time, of
which the catch-up is `608` Q4_0 launches / `84.695 ms`.  Its groups are PTQ1_0
`399.151 ms` (46.90 %), **Q4_0 MMVQ `126.843 ms` (14.90 %)** — catch-up plus
decode — attention `100.952 ms` (11.86 %), GDN `78.375 ms` (9.21 %), FWHT/Q8
`61.947 ms` (7.28 %), RMSNorm `53.967 ms` (6.34 %), other `23.939 ms` (2.81 %),
sanitize `3.250 ms` (0.38 %) and Q8_1 producers `2.735 ms` (0.32 %).

**Timed decode** (the five windows above, `909.469 ms` of span and `750.234 ms`
of kernel time): PTQ1_0 `397.478 ms` (52.98 %), attention `92.738 ms` (12.36 %),
GDN `78.375 ms` (10.45 %), FWHT/Q8 `61.927 ms` (8.25 %), RMSNorm `52.339 ms`
(6.98 %), **Q4_0 MMVQ `42.148 ms` (5.62 %)** over `1 096` launches, other
`21.535 ms` (2.87 %), sanitize `2.086 ms` (0.28 %) and Q8_1 producers
`1.608 ms` (0.21 %), with no generic `matvec` launch.  Window-start boundaries
leave the Q8_1 producer that precedes each window's first Q4_0 launch outside
that total and keep the PTQ1_0 vector products' own sanitizers inside the
sanitize total.  Durations are
CUPTI-measured kernel times under tracer overhead and are used for relative
shares only, never as throughput.  These shares are a DS4-internal census, not a
PrismML-relative measurement.

Two earlier traces remain in the workspace as supplementary evidence and no
longer support the dispatch conclusion: `q4-mmvq-trace-on.NNNN.csv` (three
segments, 72 490 records, two unobserved gaps) and the MTP-off
`q4-mmvq-trace-off.NNNN.csv` (four segments, 84 103 records).  The MTP-off trace
contains no Q4_0 product launch of either kind and no generic `matvec`,
consistent with the draft block never running when MTP is off, but it is
perturbed by CUPTI overhead and is cited only as a directional check; the
checkpoint's tensor placement explains the same fact independently.

#### Measured Q4_0 product-time change

The stage spec asks for the measured Q4_0 kernel-time change, so it is derived
from the existing raw CSVs only — no GPU rerun.  `q4-mmvq-q4-compare.py`
(read-only, deterministic) reads the Task 5 decode trace
`.superpowers/sdd/2026-12-06-bonsai-25-decode-parity/task-5-trace-on.0001.csv`
as the before side and this stage's `q4-mmvq-trace-prompt-ordinary.0001.csv`
timed decode window as the after side, and writes
`q4-mmvq-q4-compare.txt`.  The Task 5 workspace and its ledger were not
modified.

The two windows are like-for-like: 240 Q4_0 launches each, in nine launch
clusters of sizes `[24, 32, 32, 32, 32, 24, 32, 24, 8]` (30 rounds of eight
launches), with the same destination-column widths per round — the generic
`matvec_rows<2u, 4u>` covers three or four rows in one kernel while MMVQ
switches on the exact count, which is why the after census shows `3`.  The Task
5 trace holds no 5-8 column launch, so it needs no catch-up exclusion.

| Window | Launches | Total | Per launch |
| --- | ---: | ---: | ---: |
| before: generic `matvec<2u>` (192) + `matvec_rows<2u, 2u>` (24) + `matvec_rows<2u, 4u>` (24) | 240 | **33.558737 ms** | 139.828 us |
| after: Q4_0 MMVQ `ncols_dst` 1 (192) + 2 (24) + 3 (24) | 240 | **9.071514 ms** | 37.798 us |

That is a **24.487223 ms reduction (72.968 %)** of Q4_0 product time in the
matched decode windows.  The new path adds two auxiliary kernels per launch,
which the generic FP32-activation path did not run (the Task 5 trace contains
none of either): the Q8_1 producer `quantize_q8_1<false>` at 240 launches /
**0.352742 ms** and the output sanitizer `ds4_mmq_sanitize_f32_kernel` at 240
launches / **0.384808 ms**, i.e. `0.737550 ms` of new cost reported separately
and not netted into the product time (product plus auxiliary: `9.809064 ms`,
`-70.770 %`).

Caveats: both inputs are single CUPTI traces under tracer overhead, so this is a
directional kernel-time comparison and never a throughput sample; it covers the
`ordinary` prompt because that is the only prompt whose 30-round decode window
matches a Task 5 decode window launch for launch; and the two traces come from
different builds, so only the Q4_0 product lines are compared.

#### Decode and prefill benchmark

One warmup plus five measured executions per mode
(`q4-mmvq-bench-<mode>-<pass>.jsonl`, pass 0 excluded), graphs at their default,
three drafts when enabled, rates computed as total generated tokens over total
decode time and total prompt tokens over total prefill time per execution.

| MTP | Decode tok/s, median (range) | Prefill tok/s, median | Task 5 median | Delta |
| --- | ---: | ---: | ---: | --- |
| off | **73.006** (72.824-73.282) | 856.37 | 73.390 | -0.384 (-0.5 %) |
| on, three drafts | **136.783** (136.178-137.331) | 719.99 | 120.797 | +15.986 (+13.2 %) |

Raw measured decode rates: off `72.984, 73.282, 73.006, 72.824, 73.135`; three
drafts `136.908, 136.364, 137.331, 136.178, 136.783`.  Warmups reported
`72.895` and `135.900 tok/s`.  Per-prompt counters repeat exactly in all twelve
executions (`ordinary 23/8/31/4/0`, `xhigh 20/7/27/4/0`,
`medium 23/9/32/4/0`, `native-tool 18/6/24/4/0`, `multi-turn 20/7/27/4/0` as
`drafts_offered/verify_calls/verify_rows/max_rows/serial_calls`), every prompt
passes, no run truncates and no run falls back to serial decode.

| MTP | Median | PrismML target | Gap | Gap to target |
| --- | ---: | ---: | ---: | ---: |
| off | 73.006 | 100.39 | 27.384 tok/s | 27.3 % |
| on, three drafts | 136.783 | 176.71 | 39.927 tok/s | 22.6 % |

**Both PrismML targets remain unmet.**  The MTP-off median is unchanged within
run-to-run spread (-0.5 %), as expected from the checkpoint's Q4_0 placement;
the three-draft median gains 16.0 tok/s because the draft block's eight
projections now run the Q8_1-activation MMVQ product instead of the generic
FP32-activation `matvec_rows<2>`.

#### Remaining gap against PrismML

The only PrismML-relative measurement this wave can re-derive is end-to-end
throughput.  Expressed per generated token, the medians and targets of the
benchmark table are:

| MTP | Median | ms/token | Target | ms/token | Gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| off | 73.006 tok/s | 13.698 | 100.39 tok/s | 9.961 | 3.736 ms/token (27.3 %) |
| on, three drafts | 136.783 tok/s | 7.311 | 176.71 tok/s | 5.659 | 1.652 ms/token (22.6 %) |

Against that gap the measured Q4_0 MMVQ group is small: `9.071514 ms` over the
`ordinary` window's 24 generated tokens is `0.378 ms/token`, i.e. 4.74 % of the
window's `7.975 ms/token` (the harness's own `191.4 ms` `decode_ms`), and the two
auxiliary kernels add `0.031 ms/token`.  Removing the entire Q4_0 group and its
auxiliary kernels would take the `ordinary` window from `191.4 ms` to
`181.591 ms`, i.e. from 125.4 to `132.2 tok/s`, still **25.2 % short** of
`176.71 tok/s`; the group can close at most **24.7 %** of the measured
`1.652 ms/token` three-draft gap.  So the remaining PrismML gap is not a Q4_0
deficit.

The one kernel-level PrismML comparison available is the stage's measured basis
(`docs/specs/2026-12-06-bonsai-25-q4-mmvq-design.md:15-42`): grouped CUPTI
activity for the same `ordinary` three-draft prompt, DS4 against the pinned
`PrismML-Eng/llama.cpp` reference.  Its Q4_0 product line was `33.559 ms`
against PrismML's `6.760 ms`, a `26.799 ms` deficit; this stage measures
`9.072 ms` for that line in the matched window, so **`2.311 ms` of the measured
Q4_0 kernel-time gap remains, `91.4 %` of it closed**, plus `0.738 ms` of new
auxiliary kernels reported separately.  The same basis measured the other groups
before this stage as PTQ1_0 products `86.132 ms` vs `96.772 ms` (**DS4 already
ahead**), FWHT/Q8 production `13.553 ms` vs `6.116 ms`, RMSNorm `11.426 ms` vs
`7.903 ms` and attention/position `13.988 ms` vs `2.935 ms`, with totals
`179.472 ms` vs `136.871 ms`.  Two consequences follow, and neither is a
PrismML-relative claim about internal shares:

- the largest DS4-internal group, the PTQ1_0 product at `52.98 %` of decode
  kernel time, is the group that basis measures as *faster* than PrismML, which
  is exactly why its internal share cannot stand in for a PrismML-relative gap;
- with the Q4_0 line now `2.311 ms` behind instead of `26.799 ms`, the same
  basis ranks attention/position and FWHT/Q8 production ahead of Q4_0 as
  measured kernel-time deficits.

**FWHT/Q8 therefore remains a credible — not proven-dominant — next candidate.**
Proving it, or the attention/position line, needs a new measured stage against
the pinned PrismML reference; this stage neither implements nor starts one.

#### Artifacts and tracer limitation

Stage workspace `.superpowers/sdd/2026-12-06-bonsai-25-q4-mmvq/`:

- `q4-mmvq-smoke-{off,on,on-nographs}.{jsonl,log}` — live smoke runs.
- `q4-mmvq-trace-prompt.sh` and the five complete
  `q4-mmvq-trace-prompt-{ordinary,xhigh,medium,native-tool,multi-turn}.{jsonl,log,timeline}`
  with one `.0001.csv` each; `q4-mmvq-trace-aggregate.py` /
  `q4-mmvq-trace-complete-summary.txt` are the dispatch evidence of record
  (`q4-mmvq-trace-complete-summary-superseded.txt` keeps the earlier text that
  still labelled the post-prefill window as decode).
- `q4-mmvq-q4-compare.py` / `q4-mmvq-q4-compare.txt` — the read-only
  before/after Q4_0 product-time comparison against the Task 5 baseline trace
  `.superpowers/sdd/2026-12-06-bonsai-25-decode-parity/task-5-trace-on.0001.csv`
  (read-only; that workspace and its ledger were not modified).
- `q4-mmvq-trace-run.sh`, `q4-mmvq-trace-{on,off}.{jsonl,log,timeline}`,
  `q4-mmvq-trace-{on,off}.NNNN.csv` and `q4-mmvq-trace-parse.py` /
  `q4-mmvq-trace-summary.txt` — supplementary partial-timeline traces.
- `q4-mmvq-bench.sh`, `q4-mmvq-bench-{off,on}-{0..5}.{jsonl,log}`,
  `q4-mmvq-bench-driver.log`, `q4-mmvq-bench-aggregate.py`,
  `q4-mmvq-bench-summary.txt`.
- `q4-mmvq-jsonl-check.py` / `.txt` (all 23 live JSONL artifacts),
  `q4-mmvq-gguf-types.py` / `.txt`, `q4-mmvq-rebuild-tests.log`,
  `q4-mmvq-memcheck-task2.log`, `q4-mmvq-rebuild-live.log`,
  `cupti_trace2.so` (read-only tracer).

The tracer limitation is real and is reported apart from the CSV and parity
results.  `cupti_trace2.so` arms on the appearance of `CUPTI_TRACE_CONTROL` and
dumps a numbered CSV when the file disappears.  Two behaviours bound what it can
produce: a session that is still armed at process exit dumps nothing and takes
the process down with `SIGSEGV` and a 0-byte CSV (`q4-mmvq-trace-armed-nodisarm.*`
reproduces this), and a single dump large enough to cover the whole five-prompt
loop crashes inside the tracer's own dump.  Dumps of 14 034-27 063 records
succeed; the loop's ~72 000 do not.  The checked-in live harness also carries no
profiling marker (the marker is an uncommitted stash in the native worktree and
is not applied).

The dispatch evidence therefore uses the harness's existing `--prompt <id>`
option: one process per prompt, the control file created before the harness is
exec'd so the session is armed before CUDA initialisation and before the
process's first kernel, and `stdbuf -oL` so the harness's per-prompt result line
is visible when the prompt finishes.  `q4-mmvq-trace-prompt.sh` waits for that
line, pauses `100 ms` inside the measured `326.2-412.2 ms` teardown tail, and
disarms.  Each of the five prompts is thus covered end to end: armed before its
first kernel, disarmed after its last one, one nonzero CSV of 14 034-17 750
records per prompt, well under the demonstrated large-dump limit, and a clean
tracer and harness exit.  Within a prompt the CSV shows host-side gaps between
kernel launches (largest `81.9-87.6 ms`, in prefill); those are host work inside
an armed session, not unobserved intervals.  The earlier three-segment timeline
(`4.1 %` in two unobserved gaps) and the MTP-off segment trace are kept only as
supplementary and debug evidence.  Traces are not used as throughput samples.

#### Stop decision

The Q4_0 MMVQ stage is complete and the live dispatch, parity and throughput
evidence above is the source of record.  The measured Q4_0 product time fell
`24.487 ms` (`72.97 %`) in the matched decode windows, and the Q4_0 line of the
stage's measured PrismML basis is now `2.311 ms` behind instead of `26.799 ms`,
so the Q4_0 work has landed.  Both PrismML decode targets nevertheless remain
unmet and the remaining end-to-end gap is `1.652 ms/token` with three drafts;
the measured Q4_0 group can close at most `24.7 %` of that gap, and the same
basis ranks attention/position and FWHT/Q8 production ahead of Q4_0 as
kernel-time deficits.  A separately designed FWHT/Q8 stage therefore remains the
credible next candidate for an author decision; it is not started here, and no
additional kernel work, stack merge or broad reconstruction follows from this
section without that decision.

## Register/warp FWHT/Q8 stage (2026-12-09)

Status: **STAGE MEASURED; ISSUE 59 REMAINS IN PROGRESS.**  The final native and
exported changes preserve exact live tokens and improve both decode medians,
but the strict fused-kernel mean gate remains red and neither full-model decode
target is met.  This section does not claim completion of issue 59.

### Implementation and identities

- Base outer commit: `1b0f35ad45d2a329f6bc17200d2feb86e943a5fa`.
- Native commit: `c3d1997f` (`perf(ds4): use register warp Bonsai FWHT Q8`),
  exported as `patches/qwen35/0083-perf-ds4-use-register-warp-Bonsai-FWHT-Q8.patch`.
- Outer patch commit: `b67c8cf`; the other 82 patch headers changed only their
  exporter-managed commit IDs and `[PATCH n/83]` totals.
- Follow-up native commit: `088b0943` (`perf(ds4): specialize unpermuted Bonsai
  FWHT loads`), exported as
  `patches/qwen35/0084-perf-ds4-specialize-unpermuted-Bonsai-FWHT-loads.patch`.
- Outer patch commit: `990fc83`; the earlier headers changed only their
  exporter-managed commit IDs and `[PATCH n/84]` totals.
- Review metadata commit: `6377c640dea7d158b409443abbc5df0df0df4f9a`. It adds
  the required upstream, retirement, carried-commit, and pinned PrismML
  provenance to both patch ledgers. The native message-only reword preserves
  the tested tree IDs `16ccac4a7680076b0f97b82cbaa4aad5846cd41e` and
  `47f149b0f73034fd21e6e6a7ca02e2b45f933354`; no kernel or test bytes changed.
  A repeated export was byte-idempotent and canonical `ds4-check` passed.
- The fused public C entry, support/refusal predicates, launch grid, planar
  output layout, post-transform normalization, and fallback paths are
  unchanged.  The fused launch now uses 512 threads and two register-held
  values per thread.  Warp shuffles handle strides 1-16, shared scratch handles
  32-256, and the register pair handles 512.  The standalone forward/inverse
  butterfly is unchanged.  A private template specialization removes runtime
  permutation division/modulo from unpermuted loads; grouped GDN retains the
  permuted instantiation.

The fresh pre-stage traces and grouping method are in
`.superpowers/sdd/2026-12-09-bonsai-25-prismml-parity/profile-summary.md`.
They measured DS4's main fused kernel at `4.114 us` (MTP off) and `4.183 us`
(three drafts), against PrismML at `2.573 us` and `2.489 us`.  The red gates
`fwht-mean-gate-{off,on}-red.txt` recorded ratios of `1.599` and `1.680`.

### Correctness and compatibility

The existing fused public-oracle fixture now covers eight rows and two
1024-value blocks per row.  It compares every planar byte against the
standalone transform plus independent planar encoder, retains a zero row, and
checks a sign flip and a value mutation at the 512-value register boundary.
A deliberate production mutation that reversed the widest-stage register
outputs failed at row 0, byte 0 (`0x37` instead of `0x7f`); restoring the code
passed again.

Passed on the native head:

- `test-bonsai25-cuda`, including numerical, boundary, sign/permutation,
  mutation, zero/non-finite, support/refusal, graph, Q2_0, PQ2_0, generic FP32,
  and `DS4_CUDA_MMQ=0` cases;
- `test-qwen35-cuda-quant`, `test-qwen35-cuda-recurrent`, and
  `test-qwen35-cuda-attention`;
- `test-bonsai25-host`, the host half of `test-bonsai25-mtp`,
  `test-qwen35-host`, and `test-qwen35-oracle`;
- `compute-sanitizer --tool memcheck .ds4/tree/tests/test_bonsai25_cuda` with
  `ERROR SUMMARY: 0 errors`;
- `devenv shell -- ds4-check --model qwen35`;
- `devenv shell -- uv run --frozen ds4-check --model qwen35 --build --backend cpu`;
- `tools/ds4-cuda.sh env CUDA_ARCH=sm_86 uv run --frozen ds4-check --model qwen35 --build --backend cuda`.

The exported outer head also passed the complete static gate (23 hooks), the
portable shell suite (`50 passed, 0 failed`), and the model-free suite
(`493 passed`, 100% statement and branch coverage).  The old `test-qwen4-cuda`
target still reproduces its previously documented unrelated Linux Q4_K
`multi gemv out0 type 12 rows 64 T=2` mismatch; no Qwen4 source or tolerance was
changed in this stage.

### Synthetic before/after CUPTI gate

The ignored `fwht_bench.c` harness calls the real public fused tensor entry.
It ran 100 launches at each `N=1/2/4/8` and `K=1024/5120` shape on native parent
`062863a7` and native head `c3d1997f`, using the same RTX 3090, process shape,
inputs, tracer, and 800-launch count per head.

| Shape | Parent mean | Register/warp mean | New/old |
| --- | ---: | ---: | ---: |
| N=1, K=1024 | 4.021 us | 2.546 us | 0.633x |
| N=1, K=5120 | 4.012 us | 2.553 us | 0.636x |
| N=2, K=1024 | 3.996 us | 2.553 us | 0.639x |
| N=2, K=5120 | 4.022 us | 2.555 us | 0.635x |
| N=4, K=1024 | 4.011 us | 2.555 us | 0.637x |
| N=4, K=5120 | 4.027 us | 2.561 us | 0.636x |
| N=8, K=1024 | 4.019 us | 2.560 us | 0.637x |
| N=8, K=5120 | 4.089 us | 2.601 us | 0.636x |
| **Overall** | **4.025 us** | **2.561 us** | **0.636x** |

This is a **36.4% mean kernel-time reduction**, not a throughput measurement.
The new synthetic mean is near the pinned PrismML MTP-off live-trace mean of
`2.573 us`, but the workloads and trace windows differ, so it is not a live
parity claim.  The CSVs and summary are
`.superpowers/sdd/2026-12-09-bonsai-25-fwht-register/fwht-{old,new}.0001.csv`
and `fwht-synthetic-summary.txt`.

### Final live correctness and native gates

The pinned artifact is now
`/home/roche/projects/satyrn/models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf`,
size `6 232 818 944` bytes, SHA-256
`e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431`.
It was copied from `/mnt/external/bonsai25-reference/models/` and verified
against that source.  The alternate same-named file under
`Bonsai-demo/models/bonsai25-gguf/27B/` has a different hash and was not used.

On final native head `088b0943`:

- `test-bonsai25-cuda` passed, including both private kernel instantiations,
  the public byte-exact fixture, grouped permutations, graph replay, fallback,
  refusal, Q2_0, PQ2_0, generic FP32, and `DS4_CUDA_MMQ=0` coverage;
- the model-backed `test-bonsai25-mtp-cuda` passed, including off/on token
  equality, full/partial/zero acceptance, mismatch replacement, short
  continuation sync, OFF-to-ON replay, RF3 snapshot round-trip, open-verify
  refusals, and `serial_calls=0`;
- all twelve uninstrumented benchmark executions passed all five prompts with
  exact 24-token continuations, no truncation, and zero token mismatches.
  Worst selected-log-probability deltas remained `0.079053` absolute and
  `0.057912` relative, within the unchanged `0.120000/0.066000` bounds.

The three-draft counters repeated exactly in every execution:

| Prompt | Drafts offered | Verify calls | Verify rows | Max rows | Serial calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| ordinary | 23 | 8 | 31 | 4 | 0 |
| xhigh | 20 | 7 | 27 | 4 | 0 |
| medium | 23 | 9 | 32 | 4 | 0 |
| native-tool | 18 | 6 | 24 | 4 | 0 |
| multi-turn | 20 | 7 | 27 | 4 | 0 |
| **Total** | **104** | **37** | **141** | **4** | **0** |

MTP off reported zero for every counter.  The final traced MTP-off run captured
48 eligible decode islands and replayed them 1 008 times; the three-draft
verify path captured none, as required.  The traced `ordinary` results retained
exact tokens and the `23/8/31/4/0` counters.  Both tracer processes exited
cleanly, wrote complete nonzero CSVs, and left no marker change in the native
source.  Exact native, trace, gate, and benchmark commands are in
`.superpowers/sdd/2026-12-09-bonsai-25-fwht-register/task-2-commands.txt`.

### Final live CUPTI gate and grouped comparison

The final traces compare the same `ordinary` decode windows and launch counts
as the pre-stage DS4 traces.  The strict gate still fails, so no kernel-level
PrismML parity claim is made:

| Mode | Pre-stage DS4 mean | Final DS4 mean | PrismML mean | Final ratio | Gate |
| --- | ---: | ---: | ---: | ---: | --- |
| off | 4.113670 us | 2.625775 us | 2.572855 us | 1.021x | **RED** |
| on, three drafts | 4.183181 us | 2.675972 us | 2.489259 us | 1.075x | **RED** |

Thus the main kernel mean fell **36.2% off** and **36.0% on**.  The follow-up
specialization reduced the unpermuted register count from 28 to PrismML's 26;
the grouped permutation remains at 28.  A separate static-shared-memory probe
changed the synthetic mean from `2.477980` to `2.478399 us`, so it was reverted
as neutral.  The final specialization's synthetic mean is `2.478 us`, but the
live gate above is the acceptance result.

The grouped comparison is:

| Mode | Pre-stage FWHT/Q8 | Final FWHT/Q8 | PrismML | Pre-stage deficit | Final deficit |
| --- | ---: | ---: | ---: | ---: | ---: |
| off | 38.033 ms | 24.317 ms | 15.919 ms | 22.114 ms | **8.398 ms** |
| on, three drafts | 14.020 ms | 9.148 ms | 6.116 ms | 7.905 ms | **3.032 ms** |

This closes about **62% of the original FWHT/Q8 deficit in each mode**.  Final
DS4 first-to-last host gaps are `48.766 ms` off and `33.225 ms` on, versus
`85.750/37.729 ms` in the pre-stage traces.  These are single-trace observations,
not host-overhead optimizations: the PrismML spans remain a different server
window with cached prefill, and trace-to-trace host variation is not a
like-for-like end-to-end measurement.  Full launch counts, groups, and spans
are in `profile-group-summary.txt`; the red gate output is preserved in
`fwht-specialized-mean-gate-{off,on}.txt`.

### Final uninstrumented benchmark

One warmup plus five fresh measured executions per mode ran on the tree now
identified by native `088b0943`, with final outer metadata commit `6377c64`,
RTX 3090 / `sm_86`, context 4096,
default graphs, greedy seed 1, and the pinned model.  Three-draft runs used
`p_min=0`.  Rates are total prompt tokens over total prefill time and total
generated tokens over total decode time for each execution; pass 0 is excluded
from every median and range.

| MTP | Previous decode median | Final decode median (range) | Delta | PrismML target | Remaining gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| off | 73.006 | **75.945** (75.738-76.142) | +2.939 (+4.0%) | 100.39 | 24.445 tok/s (24.4%) |
| on, three drafts | 136.783 | **138.809** (138.090-139.828) | +2.026 (+1.5%) | 176.71 | 37.901 tok/s (21.4%) |

| MTP | Previous prefill median | Final prefill median (range) |
| --- | ---: | ---: |
| off | 856.37 | **854.314** (849.986-861.503) |
| on, three drafts | 719.99 | **710.170** (693.376-722.834) |

Raw measured decode rates are off `75.738, 75.945, 75.873, 75.949, 76.142`
and on `138.408, 139.828, 138.090, 139.066, 138.809` tok/s.  Warmups reported
`76.002` and `138.809` tok/s respectively.  No successful measured run was
discarded and no traced execution contributed to these rates.  Raw JSONL, logs, and
`benchmark-summary.txt` are under the stage evidence directory.

One earlier warmup attempt refused an unexpected transient artifact hash before
opening the model; it supplied no benchmark sample.  The local and reference
files then compared byte-for-byte equal, three consecutive local hashes matched
the pin, and the inode/timestamps showed no write.  The successful retry
overwrote the failed attempt's JSONL/log pair; the refusal remains in the
session record and no artifact from that attempt is included in the evidence.

### Final compatibility and export gates

The final branch passed the complete static gate (23 hooks), portable shell
suite (50/50), and model-free suite (493 tests, 100% statement and branch
coverage).  Bonsai host tests, Qwen 3.5 host gates and graph oracle, and Qwen
3.5 CUDA quant, recurrent, and attention suites passed.  Final
`compute-sanitizer --tool memcheck .ds4/tree/tests/test_bonsai25_cuda` reported
`ERROR SUMMARY: 0 errors`.

A repeated `ds4-export` made no patch changes.  Canonical
`ds4-check --model qwen35`, a pristine CPU reconstruction, and a pristine
`sm_86` CUDA reconstruction passed.  The native tree is clean; no profiling,
benchmark, build, or scratch-tree artifacts are staged.  `test-qwen4-cuda`
still exits 2 at the previously documented Linux Q4_K `multi gemv` failure;
the pristine pre-FWHT baseline `062863a7` reproduces the same exit at the same
point.  This section does not claim that suite passes or attribute the failure
to this Bonsai-only patch pair.

### Remaining gaps and issue 59 stop decision

**Both full issue 59 decode targets remain unmet, and the strict fused-kernel
mean gate is still red.**  This stage is retained because exact correctness and
MTP behavior hold and both uninstrumented decode medians improve.  It is not a
claim of full PrismML parity.

On the final grouped basis, the largest remaining off deficits are RMSNorm
`16.487 ms`, GDN/convolution `8.585 ms`, and FWHT/Q8 `8.398 ms`; with three
drafts they are attention/position `11.041 ms`, GDN/convolution `7.750 ms`,
RMSNorm `3.430 ms`, and FWHT/Q8 `3.032 ms`.  PTQ1_0 products remain ahead of
PrismML in both modes.  These rankings guide a separate author-approved stage;
this FWHT stage does not start another optimization or claim that closing its
remaining kernel gap would reach the end-to-end targets.

## Float4 weighted RMSNorm stage (2026-12-10)

Status: **STAGE ACCEPTED; BOTH STRICT STANDALONE TARGETS PASS; ISSUE 59 REMAINS
OPEN.** Exact tokens and built-in MTP behavior hold. Both uninstrumented decode
medians improve, but neither full decode target is met.

### Implementation and identities

- Outer base commit: `923532e8fb61a7c0086ba85660353b4b5ee4a611`.
- Native commit: `8cf37412e47e16d94a0acc4c265f398db8373915`
  (`perf(ds4): add float4 Bonsai RMSNorm`).
- Exported patch:
  `patches/qwen35/0085-perf-ds4-add-float4-Bonsai-RMSNorm.patch`.
- Reference: PrismML `41c86f7d6d0ab27c5d0529958d7ee7aa3091309f`,
  specifically the weighted float4 arithmetic in `norm.cu` and `common.cuh`.
- The patch changes only `ds4_bonsai25_cuda.cuh`, `ds4.c`, `ds4_gpu.h`,
  `Makefile`, `tests/test_bonsai25_cuda.c`, and
  `tests/test_bonsai25_rms_norm_dispatch.c`.

The public native entry accepts aligned 5120-wide F32 tensors with one through
eight rows. It returns `1` after a launch, `0` for unsupported input before a
launch, and `-1` for a launch failure. One 1024-thread block handles each row.
Two register float4 slots hold every input before any output store. The kernel
uses the approved float4 expression and 32-warp shuffle reduction.

The CUDA-only dispatch helper changes the attention, FFN, and output norm calls
in `qwen35_graph_forward_tokens`. Qwen and other models retain the generic
entry. Unsupported Bonsai inputs also retain that entry. No other RMSNorm call
site changes.

The patch carries `Reference`, `Upstream`, `Native-change`, `Retire-when`, and
`Carried-commits` trailers. Its `From` line records the final native hash.
`Carried-commits: none (authored here)` follows the series convention for an
authored commit. A repeated forced export was byte-idempotent across the full
series. The first 84 patches changed only their exporter-managed totals.

### Numerical and native gates

The native tests cover rows 1, 2, 3, 4, and 8, disjoint and exact in-place
buffers, zero and mixed-magnitude rows, negative values, non-unit weights,
changed inputs, guard bytes, NaN, and infinity. Expected binary32 values use an
independent emulation of the approved float4 and reduction order. A separate
double-precision calculation supplies the scale-aware `1e-5` bound. Refusal
cases cover invalid ranges, short buffers, unsupported shapes, misalignment,
and partial overlap without modifying the output canaries.

A separate CUDA-only dispatch test includes the engine translation unit and
uses linker wrapping, with no production test hook. It proves that supported
Bonsai input selects only the specialized entry, unsupported Bonsai input falls
through to the generic entry, Qwen selects only the generic entry, and a
supported-launch failure returns false without a generic retry. Accepted calls
also preserve four trailing guard floats in both in-place and out-of-place
modes.

Four discriminating mutations failed as intended: reordered vector sums, an
omitted second vector, an early second-store position, and a skipped final warp
reduction. The separate first-store mutation still passed and is recorded as
non-discriminating, so it is not counted as a failed mutant. Three dispatch
mutations also failed at their intended assertions: lost generic fallback,
Qwen routed to the specialized entry, and an ignored launch failure. The
restored implementation passed the Bonsai CUDA and host suites. The final tree also
passed Bonsai built-in MTP CUDA, Qwen host, Qwen graph oracle, and Qwen CUDA
quant, recurrent, and attention suites. Final memcheck of both updated CUDA
test executables reported `ERROR SUMMARY: 0 errors`.

Ordinary live calls passed with default graphs and with
`DS4_CUDA_DECODE_GRAPHS=0` in both MTP modes. Their tokens and counters matched
exactly. `test-qwen35-graph` is Metal-only in this Makefile and was not run on
Linux. The Linux graph oracle passed. This stage did not rerun the known Qwen4
CUDA Q4_K `multi gemv` failure and does not claim that it passes.

### Synthetic public-entry benchmark

The same pointers, inputs, 20 warmups, and 100 measured launches per shape ran
for both entries. Each mode produced exactly 400 weighted-norm launches.

| Rows | Generic mean | Specialized mean | Speedup |
| ---: | ---: | ---: | ---: |
| 1 | 21.033920 us | 5.775800 us | 3.642x |
| 2 | 21.456970 us | 7.251560 us | 2.959x |
| 4 | 22.060840 us | 10.087150 us | 2.187x |
| 8 | 25.324180 us | 16.504830 us | 1.534x |

These synthetic timings are diagnostic. The live launch gate and fresh
full-corpus benchmarks determine acceptance.

### Live launches and strict standalone targets

The ordinary-decode CUPTI traces used the pinned model and the temporary decode
marker. The marker was reversed after the captures, and its source file had no
remaining diff.

| Mode | Pre-stage generic | Specialized | Residual generic | Specialized mean | PrismML standalone mean | Strict target | Result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| off | 2967 | 2967 | 0 | **2.977274 us** | 3.590100 us | 3.590287 us | **PASS** |
| on, three drafts | 1115 | 1032 | 83 | **2.918537 us** | 3.213648 us | 3.213649 us | **PASS** |

The off specialized total is `8.833572 ms`. The on specialized total is
`3.011930 ms`. The 83 residual on launches total `0.855266 ms` at
`10.304410 us` each on average. They come from the three separate weighted
norms in `builtin_mtp_forward_rows`: 30 attention, 30 FFN, and 23 output norms.
Those call sites are outside the approved three-call-site scope. The evidence
gate allows exactly this documented residue for the on ordinary trace. It
still rejects any generic launch by default. This report does not claim zero
generic launches with MTP on.

The strict comparison includes only PrismML's standalone
`rms_norm_f32<1024, 4, true, true, ...>` kernel. It excludes PrismML's
`add_rms_norm_f32` kernels. Standalone kernel parity therefore passes in both
modes, but full model parity does not follow from that result.

### Grouped RMSNorm result

The grouped basis uses the same PrismML traces as the FWHT stage. The PrismML
RMSNorm group includes standalone and add-fused norms. The final DS4 group
includes the specialized launches and the 83 residual MTP launches.

| Mode | Previous DS4 group | Final DS4 group | PrismML group | Final DS4 minus PrismML |
| --- | ---: | ---: | ---: | ---: |
| off | 31.577252 ms | **8.833572 ms** | 15.090744 ms | **-6.257172 ms** |
| on, three drafts | 11.333020 ms | **3.867196 ms** | 7.902646 ms | **-4.035450 ms** |

DS4 is ahead of PrismML for the grouped RMSNorm line on this measured basis.
This does not replace the strict standalone gate or the end-to-end targets.

### Full-corpus parity and fresh benchmarks

Seven complete executions per mode passed: one parity run, one warmup, and five
measured runs. Every prompt produced the exact 24 reference tokens within the
existing log-probability bounds. No prompt truncated or used serial decode.
The five-prompt on counters remained `104/37/141/4/0` as
`drafts_offered/verify_calls/verify_rows/max_rows/serial_calls`.

Per-prompt on counters also remained exact: ordinary `23/8/31/4/0`, xhigh
`20/7/27/4/0`, medium `23/9/32/4/0`, native-tool `18/6/24/4/0`, and multi-turn
`20/7/27/4/0`. The off counters were zero throughout. The two graph-disabled
ordinary runs matched the same tokens and counters.

Benchmark rates use total generated tokens over total decode time per
execution. Pass 0 is excluded from every median and range.

| MTP | Previous decode median | Final decode median (range) | Delta | PrismML target | Remaining gap |
| --- | ---: | ---: | ---: | ---: | --- |
| off | 75.945 | **81.878** (79.156-82.542) | +5.933 (+7.8%) | 100.39 | 18.512 tok/s (18.4%) |
| on, three drafts | 138.809 | **147.565** (144.196-148.093) | +8.756 (+6.3%) | 176.71 | 29.145 tok/s (16.5%) |

| MTP | Final prefill median (range) |
| --- | ---: |
| off | **854.919** (835.639-871.699) tok/s |
| on, three drafts | **719.905** (707.923-725.962) tok/s |

Raw measured decode rates are off `82.423, 79.381, 82.542, 81.878, 79.156`
and on `148.057, 144.196, 148.093, 146.449, 147.565` tok/s. Warmups reported
`82.113` and `147.692` tok/s. No successful run was discarded, and no traced
execution contributed to these rates.

| MTP | Prompt | Decode median | Inclusive range |
| --- | --- | ---: | ---: |
| off | ordinary | 81.716 | 77.369-82.902 |
| off | xhigh | 82.136 | 79.655-82.220 |
| off | medium | 82.136 | 78.150-83.045 |
| off | native-tool | 81.549 | 80.241-82.361 |
| off | multi-turn | 81.855 | 79.497-82.787 |
| on | ordinary | 141.426 | 140.187-141.677 |
| on | xhigh | 159.787 | 159.046-160.107 |
| on | medium | 134.078 | 129.450-134.454 |
| on | native-tool | 149.719 | 148.057-150.754 |
| on | multi-turn | 157.480 | 138.889-159.257 |

All rates in this table are tok/s. The complete JSONL and log pairs,
`benchmark-summary.txt`, `benchmark-per-prompt.txt`, and `parity-summary.txt`
are under the stage evidence directory.

### Export and outer gates

Canonical `ds4-check --model qwen35` passed. Pristine CPU and `sm_86` CUDA
reconstructions built successfully through the uv-provided `ds4py`. The outer
static gate passed all hooks. The portable shell suite passed 50/50. The
model-free suite passed 493 tests with 100% statement and branch coverage.

### Remaining gaps and stop decision

Retain this stage. Both strict standalone targets pass, exact correctness and
MTP behavior hold, and both fresh decode medians improve. Issue 59 remains open
because the `100.39` and `176.71` tok/s full decode targets remain unmet.

With RMSNorm now ahead on the grouped basis, the remaining off deficits include
GDN/convolution `8.585 ms`, FWHT/Q8 `8.398 ms`, and attention/position
`6.840 ms`. The on deficits include attention/position `11.041 ms`,
GDN/convolution `7.750 ms`, FWHT/Q8 `3.032 ms`, and Q4_0 `2.348 ms`. These
values reuse the other groups from the final FWHT traces and replace only the
RMSNorm group with fresh evidence. PTQ1_0 products remain ahead in both modes.

The 83 generic built-in-MTP launches are also a bounded follow-up candidate.
They need a separate design because this stage explicitly excludes other call
sites. No further optimization or PR action starts here.

## Split-key grouped attention (2026-12-11)

Status: **STAGE MEASURED; STRICT ATTENTION GATES PASS; ISSUE 59 REMAINS IN
PROGRESS.** The split-key tile improves both fresh decode medians, but the
`100.39` and `176.71` tok/s full-model targets remain unmet.

### Implementation and export

- Native commit: `d11f7669010b7ffefe421455d38547329795fc7e`.
- Exported patch:
  `patches/qwen35/0086-perf-ds4-split-Bonsai-short-row-tensor-attention.patch`.
- `attention_group` accepts contiguous key splits and writes the existing
  `(max, denominator, accumulator)` partial layout. One through eight dense
  Qwen3.5 rows use at most eight splits and the existing `attn_merge` gate.
  Generic Qwen dispatch remains unchanged.
- Qwen3.5 partial scratch now covers eight rows. Only CUDA trunk short
  attention and built-in NextN attention use the new public entry; Metal keeps
  its old generic calls. A separate flag preserves split scalar fallback only
  for trunk rows 1-2, with unsplit fallback for trunk rows 3-8 and NextN.
  Quality mode, sparse handling, and prefill FA behavior remain.
- The public entry refuses dense key counts above `INT32_MAX`, proving its
  32-bit split endpoints and tile offsets cannot wrap. Apple preprocessing
  leaves only the shared header declaration and no short-entry call. This is a
  source-level audit, not a macOS link or `test-qwen35-graph` run.
- The forced second export was byte-idempotent across all 86 patches.
  Canonical patch reconstruction passed, and pristine CPU and `sm_86` CUDA
  trees built through the locked uv-provided `ds4py`.

### Numerical and memory gates

Twenty public-entry cases compare against an independent double oracle at
one through eight rows and depths through 2600. The worst absolute error was
`1.14e-6`, within the `5e-5` limit. Empty splits, NaN-poisoned unused cache,
partial canaries, null/undersized and wrapping-position refusal without a
launch passed. Forced fallbacks are byte-equal to the exact baseline generic
calls for both trunk and NextN policies at every row count.

The native head passed Bonsai host/CUDA, model-backed built-in MTP CUDA, Qwen
host, Qwen graph oracle, and Qwen CUDA quant/recurrent/attention suites.
`test-qwen35-graph` is Metal-only in this Makefile and was not applicable on
Linux. Compute-sanitizer memcheck reported zero errors for both the changed
short-row tests and the complete built-in MTP CUDA test.

The full Qwen4 CUDA binary still stops at the previously reproduced unrelated
`multi gemv out0 type 12 rows 64 T=2` mismatch: got `0.027601`, reference
`0.023279`. Baseline test source with scalar attention reproduces the same
values. This stage does not claim that full binary passes.

### Strict standalone and live launch gates

The evidence benchmark covers one and four rows at exactly 64, 65, 96, and
127 keys, with one warm-up and eight measured repetitions. Each logical call
includes its grouped launch and merge. The parser self-test rejects missing
and unmatched merges.

| Rows | Calls | Failed unsplit mean | Split grouped + merge mean | PrismML limit | Result |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 32 | 13.468 us | **10.802063 us** | 11.085 us | **PASS** |
| 4 | 32 | 13.438 us | **12.626063 us** | 12.638 us | **PASS** |

These are fresh post-review results from the bounded 32-bit device loop. An
intermediate 64-bit-loop run failed at `11.955063/13.343000 us`; it added
device arithmetic and included three large outliers. The final implementation
rejects unsupported ranges on the host instead and retains the original
32-bit loop. The failed trace remains in the evidence and no limit changed.

Fresh ordinary CUPTI traces also passed. MTP off had 368 one-row calls at
`8.984571 us`. Three-draft mode had 38 one-row, 2 two-row, 4 three-row, and
112 four-row calls; the four-row mean was `10.757143 us`. Every grouped launch
had grid `z=8` and exactly one following merge. A forced-scalar live run used
only the old scalar kernel and passed parity. The generic grouped numerical
suite passed; a separate short generic CUPTI capture missed its marker window
and is not used as evidence.

Raw evidence is under
`.superpowers/sdd/2026-12-10-bonsai-25-split-attention/`, including
`review32-short-attention-gate.log`, `live-split-{off,on}-summary.json`,
`final-live-{off,on}.log`, and the parser self-test and baseline RED logs.

### Full-corpus parity and fresh benchmarks

Twelve complete uninstrumented executions passed: one warm-up and five
measured runs per mode. Every prompt produced the exact 24 reference tokens
with no truncation. Worst selected-log-probability deltas stayed `0.079053`
absolute and `0.057912` relative, within the unchanged `0.120000/0.066000`
bounds. No traced execution contributed to the rates.

The on counters were stable in every run at `102/37/139/4/0` for drafts
offered, verify calls, verify rows, max rows, and serial calls. Per-prompt
counters were ordinary `21/8/29/4/0`, xhigh `20/7/27/4/0`, medium
`23/9/32/4/0`, native-tool `18/6/24/4/0`, and multi-turn `20/7/27/4/0`.
Off counters were zero. The small acceptance-change from the prior stage did
not alter final tokens or violate the log-probability contract. After the
review fixes, one additional complete run per mode also passed with identical
worst deltas, exact untruncated tokens, and on counters `102/37/139/4/0`.

Rates use total generated tokens over total decode time. Pass 0 is excluded
from medians and ranges.

| MTP | Previous median | Split-key median (range) | Improvement | Full target | Remaining gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| off | 81.878 | **83.641** (77.595-84.264) | +1.763 (+2.2%) | 100.39 | 16.749 tok/s |
| on, three drafts | 147.565 | **159.681** (158.940-160.449) | +12.116 (+8.2%) | 176.71 | 17.029 tok/s |

Measured decode rates were off `84.151, 83.641, 78.714, 77.595, 84.264` and
on `160.449, 158.940, 159.681, 159.405, 160.128` tok/s. Warmups reported
`82.833` and `160.321` tok/s. Prefill medians were `841.812` off and
`703.635` on tok/s. Per-prompt medians and ranges are in
`benchmark-per-prompt.txt`; aggregate rates and parity are in
`benchmark-summary.txt` and `parity-summary.txt`.

### Outer gates and decision

The complete static gate passed, the portable shell suite passed 50/50, and
the model-free suite passed 493 tests with 100% statement and branch coverage.

The first fresh whole-change reviewer required Metal dispatch, fallback,
overflow, and metadata fixes. The amended second review found no Critical,
Important, or Minor issues and approved proceeding. It preserved two residual
limits: no macOS link/runtime test was available on this Linux host, and the
four-row standalone mean has about `0.012 us` headroom, so this result must
not be generalized to other GPUs or future runs without fresh measurement.

Retain this bounded optimization: its strict kernel gates, correctness,
sanitizers, reconstruction, and live improvement checks pass. Issue 59 stays
open because neither full decode target is met. No further optimization or PR
action follows from this stage without a separate decision.

## 2026-12-12 GDN conv/prep experiment: rejected

The follow-up shared-window convolution/prep experiment passed byte equality,
mutation, memcheck, graph, MTP, and Apple-source checks, but failed both strict
standalone performance gates. Fresh 100-sample CUPTI means with resident
weights were `3.746940 µs` for ordinary T=1 (limit `2.866 µs`) and
`7.354280 µs` for four-row verify (limit `3.423 µs`). Verify was also
`1.354190 µs` slower than its old `conv_verify + gdn_prep` pair. Ordinary T=2
was supplementary at `5.019230 µs`, versus `5.538560 µs` old.

The ordinary complete front improved from `8.788035` to `7.367325 µs`, but
could not waive the standalone failure. The verify complete front regressed
from `11.525415` to `12.879605 µs`. The native experiment was reset to
`d11f7669010b7ffefe421455d38547329795fc7e`; no live throughput, patch export,
or issue-level acceptance claim follows. Full measurements and commands are
in `.superpowers/sdd/2026-12-11-bonsai-25-gdn-conv-prep/`.

## 2026-12-12 eight-lane GDN scan: verify-only accepted

### Implementation and identities

Native commit `d43024a308dd7e597b759bac33ceaf24439be115` adds an eight-lane
D=128 scan. Patch `0087-perf-ds4-add-exact-eight-lane-GDN-scan.patch` exports
that commit with full provenance and the MIT license for the adapted source.
The final dispatch serves only four-row verify. Ordinary decoding stays on the
old scan. The public entries, generic scan, and graph call sites did not change.
Evidence and exact commands are under
`.superpowers/sdd/2026-12-12-bonsai-25-gdn-scan/`.

### Numerical, dispatch, and memory gates

The public-entry fixtures compare old and new output bytes, final-state bytes,
snapshots, input bytes, and guard bytes. They cover mixed magnitudes, zero rows,
D=64, T=2, T=3, unaligned input, and the global fallback. Verify also leaves its
input state unchanged. Deliberate wrong-lane and reduction-order mutations fail
at output bytes 0 and 8. The restored fixtures pass. Ordinary, verify, and
model-backed MTP memchecks each report zero errors.

Both initial L8 variants use 56 registers and no spills. Final CUPTI dispatch
checks pass eight cases. Eligible verify uses `gdn_scan_l8`; ordinary and every
fallback use `gdn_scan`. Apple preprocessing contains no L8 symbol or fallback
reference. This is a source audit, not a macOS build or run.

### Standalone performance gates

Each arm used nine warmups and 21 measured pairs at `Hk=16,Hv=48,D=128`. The
analyzer used `random.Random(59)`, 10,000 paired resamples, and sorted element
9499 for the 95% upper bound. Raw nanosecond durations and the analyzer are in
the evidence directory.

| Shape | Old mean | L8 mean | Mean ratio | Upper bound | Rule | Result |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Ordinary T=1 | 7212.238 ns | 6055.571 ns | 0.839624 | 0.894481 | ratio <= 0.95 | PASS |
| Verify T=4 | 14482.381 ns | 8330.714 ns | 0.575231 | 0.616944 | ratio <= 0.90 | PASS |
| Ordinary T=2 | 8545.524 ns | 8519.667 ns | 0.996974 | 1.007021 | no threshold | REPORTED |

Both T=2 arms use the old `gdn_scan` fallback. Its ratio and upper bound are
descriptive. An upper bound above 1 does not fail a promotion gate.

### Live acceptance and ordinary rejection

The live configurations isolate the candidates in one binary. A disables all
L8. B disables ordinary L8 and retains verify L8. C enables both candidates.
Each gate used one warmup per configuration and five fresh alternating pairs.
All 35 executions produced exact five-prompt tokens and valid selected
log-probability bounds. Three-draft counters stayed `102/37/139/4/0` for drafts
offered, verify calls, verify rows, max rows, and serial calls. MTP-off counters
stayed zero.

| Gate | First median | Second median | Ratio | Result |
| --- | ---: | ---: | ---: | --- |
| A/B, three drafts | A 120.676 | B 133.393 | 1.105380 | PASS |
| A/C, MTP off | A 67.002 | C 67.973 | 1.014501 | PASS |
| B/C, three drafts | B 128.894 | C 124.430 | 0.965367 | FAIL |

The A/B samples were A `120.676, 128.219, 129.688, 114.943, 120.253` and B
`136.705, 134.635, 124.779, 133.393, 121.877` tok/s. The A/C samples were A
`72.851, 67.291, 64.468, 67.002, 65.072` and C
`62.477, 62.647, 68.023, 68.642, 67.973` tok/s. The B/C samples were B
`132.655, 131.536, 125.013, 124.468, 128.894` and C
`124.430, 121.877, 126.676, 129.955, 123.406` tok/s.

Ordinary L8 failed the required B/C comparison. The exported source therefore
removes ordinary dispatch and its ordinary-only environment switch. The earlier
A/B result remains valid because verify code and inputs did not change. The
final verify-only source also passed a fresh MTP-off run with 5/5 exact prompts,
no truncation, and worst deltas `0.079053` absolute and `0.057912` relative.
That run is a correctness regression, not an MTP-off speed claim.

Historical medians remain `83.641` tok/s off and `159.681` tok/s with three
drafts. They did not replace the fresh paired gates. The full targets remain
`100.39` and `176.71` tok/s. Neither fresh distribution reaches those targets.

### Native, export, and outer gates

Qwen host and graph-oracle suites, generic CUDA quant/recurrent/attention,
Bonsai host/CUDA, ordinary graph capture/replay, and host/model-backed MTP pass.
The full `tests/test_qwen4_cuda` binary stops at
`multi gemv out0 type 12 rows 64 T=2`: got `0.027601`, reference `0.023279`,
absolute delta `0.004322`, relative delta `0.004476`. A clean build of exact
parent `d11f7669010b7ffefe421455d38547329795fc7e` fails with identical values.
This pre-existing limitation is not an L8 regression. The focused scan tests
pass separately.

Two final exports are byte-idempotent. Pristine reconstruction, an explicit CPU
build, and an explicit `sm_86` CUDA build pass. The reconstructed tree also
builds and passes both focused ordinary and verify fixtures. All static hooks
pass. The shell suite passes 50/50. The model-free suite passes 493 tests with
100% statement and branch coverage.

The fresh whole-change review found no Critical issues. Its two Important
evidence gaps were T=2 timing and focused checks from the reconstruction. Both
gaps were closed and independently rechecked. The final re-review found no
Critical or Important issues and approved the outer commit. Independent
unaligned-output and unaligned-state cases remain an optional coverage gap.

Issue 59 stays open. This stage proves a bounded three-draft verify improvement
on the RTX 3090. It does not prove an MTP-off improvement, full target parity,
or macOS runtime behavior.

## 2026-12-12 MLP tail decode island: accepted

A fresh decode-window CUPTI trace on exported head `d9cf042` put 18.0 % of the
MTP-off decode span and 35.5 % of the three-draft span outside kernel time. The
MTP-off arm launched 1 353 kernels per token and left 64 % of them eager, at a
1.25 µs median gap between launches. That gap total, 1.91 ms per token, by
itself exceeded the whole 1.995 ms gap to the off-mode target. The eager set was
dominated by the dense trunk layers' feed-forward tail, which every layer
encoded as five separate launches.

### Island coverage and correctness

Patch `0088` makes the post-attention norm, gate and up projections, SwiGLU and
down projection island 2 of the decode-graph store. Only the one-row decode
shape is captured, because the graph key carries no row count. Verify and batch
shapes, steering, stage and expert profiling, debug prefixes and
graph-disabled builds stay eager. A refused capture is aborted and re-encoded
eagerly, and the key carries this graph's buffers, so a capture cannot replay
against another session's allocations.

A new harness gate, `BONSAI25_REQUIRE_MLP_TAIL_GRAPH`, requires one replay per
trunk layer per generated token. It failed before the patch with
`replayed 1008 decode graphs for 24 tokens; every trunk layer's MLP tail needs
at least 1536`, and passes after it. Tokens, selected ids, and log-probability
deltas are unchanged: `0.031521` absolute and `0.021079` relative on the
ordinary prompt, with zero token mismatches. MTP-on counters are unchanged at
`21/8/29/4/0`, and the graphs-disabled arm keeps identical parity.

### Standalone performance gates

Five ordinary prompts, one run each, graphs on versus graphs off in the same
session sequence:

| Arm | decode_ms per prompt | median | tok/s |
|---|---|---:|---:|
| island 2 replay | 283.4, 274.9, 276.2, 275.6, 276.7 | 276.2 | 86.89 |
| graphs off | 293.7, 294.7, 295.8, 296.7, 300.8 | 295.8 | 81.14 |

Every prompt passed parity in both arms. The island is 6.6 % faster on decode
in this paired comparison. Scaling the historical `83.641` median by the same
ratio gives about `89.6` tok/s, so the off-mode target of `100.39` is still
unmet; this is task 1 of four in the decode-overhead stage.

### Native, export, and outer gates

The canonical tree at head reproduces the fixture, `ds4-check` reconstructs the
series from `0088`, and the shell suite passes 50/50.

The remaining decode-overhead work, in spec order: capture the eager prefix with
a device-side position, capture verify mode with draft tokens in device memory,
and select the MTP prefix on device.

### Task 2: attention prefix island

The attention norm and q/k/v projections of a gated-attention layer do not read
the rope position; `ds4_gpu_qwen35_attn_prep_tensor` is the first call that
does. Patch `0089` makes that prefix island 3, so four launches per attention
layer replay instead of encoding.

The gate had to change shape. Island 1 replays on only 42 of 64 trunk layers,
so a total-replay threshold cannot isolate a new island. The CUDA layer now
counts replays per island id, and the session reports how many trunk layers take
the gated-attention path (16 of 64 here, matching the documented three-GDN-to-one
attention pattern). The harness requires one island-3 replay per such layer per
replayed token, and both island gates subtract the warm, capture and
first-replay forwards. Before the patch the gate failed with
`replayed the attention prefix 0 times for 24 tokens; 16 gated-attention layers
need at least 384`; after it, 336 replays satisfy the formula and parity is
unchanged at `0.031521` absolute and `0.021079` relative with zero mismatches.

Five ordinary prompts, one run each:

| Arm | median decode_ms | tok/s |
|---|---:|---:|
| islands 1-3 | 269.1 | 89.19 |
| graphs off | 296.6 | 80.92 |

The island pair is 9.3 % faster than no graphs on this comparison, and island 3
alone accounts for 2.6 % over the Task 1 median of 276.2 ms. Scaling the
historical `83.641` median by the same ratio gives about `92.2` tok/s, still
short of `100.39`. MTP-on is unchanged: counters `21/29`, parity passing.

Next: capture the attention block itself, which needs the decode position in
device memory, then verify mode, then on-device MTP selection.

### Task 3: decode islands under verify rows

Islands 2 and 3 read neither a draft token nor the rope position, so the verify
refusal in `0081` was about the row count, not correctness. Patch `0090` carries
the row count in the graph key's variant field and keeps one store slot per
captured shape, so a four-row verify pass replays the MLP tail and the attention
prefix instead of encoding nine launches per layer. Island 1 keeps its refusal,
because that island is the one whose key would depend on the drafts.

The harness gate now derives its expectation from forwards rather than tokens: a
verify pass is one forward for every trunk layer. Before the patch the gate
failed with `replayed 0 decode graphs over 8 forwards; 64 trunk layers need at
least 320`; after it, the same gate passes with parity unchanged.

Three repeated five-prompt runs per arm, MTP on:

| Arm | five-prompt medians | median |
|---|---|---:|
| islands 2-3 in verify | 164.7, 165.7, 166.6 | 165.7 |
| graphs off | 171.6, 168.9, 167.7 | 168.9 |

The arms separate: the slowest graphs-on run beats the median graphs-off run.
The gain is 1.9 % on the three-draft arm, far smaller than the 2.94 ms/token of
on-mode overhead, because most of that overhead is the per-forward host stall in
`verify_select`, not launch count.

Remaining: on-device MTP selection (Task 4), then the attention block itself,
which needs the decode position in device memory.

### Task 4: premise falsified by measurement

The decode-overhead spec attributed the on-mode per-forward stall to
`verify_select` copying and scanning one 150 k-vocabulary row per verify row.
Timing the four built-in MTP phases in the live harness, three ordinary-prompt
runs, 24 tokens each:

| Phase | ms per run | ms per token |
|---|---:|---:|
| draft | 46.0 | 1.9 |
| verify | 124.9 | 5.2 |
| select | 3.5 | 0.15 |
| commit | 11.4 | 0.47 |

Selection is 0.15 ms/token, so an on-device selection kernel would be worth
under 1 % of the on-mode budget and does not justify a new engine API and
kernel. The measured stall sits inside `verify`, which bundles the forward with
host staging and a `T`-row logits readback of 2.4 MB per four-row pass. Patch
`0091` keeps the phase timers in the harness so the split can be measured
rather than guessed, and the spec and plan record the re-plan.

### Task 4: measured split, and what replaces it

The verify pass was split into forward and readback with monotonic timers. Three
ordinary-prompt runs, MTP on, 24 tokens each:

| Phase | ms/token |
|---|---:|
| verify forward, including in-forward launch gaps | 4.97 |
| draft | 1.95 |
| commit | 0.47 |
| verify readback, 2.4 MB per four-row pass | 0.33 |
| select | 0.15 |

The sum, `7.87` ms/token, matches the traced `8.27` within run variance, so the
accounting is complete. Selection is 0.15 ms/token and on-device selection is
dropped as a target.

What remains is the in-forward launch gap, about 1.6 ms/token, which only more
capture removes. The verify attention block is the last uncaptured region and
would need a draft-independent graph key. The cheap follow-up is readback
trimming: only the accepted prefix's rows need to leave the device, worth about
0.2 ms/token. Commit is 0.47 ms/token and untested as a target.

### Residual add folded into island 2: rejected

The post-FFN residual add is position-free and adjacent to the down projection,
so folding it into island 2 removes 64 eager launches per token. The change
built, kept parity exact in both MTP arms, and kept both graph gates passing.

It failed its performance gate. With a discarded warm-up run and three measured
five-prompt runs per arm, MTP off:

| Arm | decode_ms medians | median |
|---|---|---:|
| add in island 2 | 281.6, 273.0, 268.8 | 273.0 |
| graphs off | 293.1, 293.0, 293.9 | 293.0 |

The paired gain is 6.8 %, against 9.3 % for the same comparison before the
change, so the change is not shown to help. The card was also clocked down to
210 MHz at the start of that session and only reached 1965 MHz after a full
pass, so the first readings of a session run low; the trend inside the
on-island arm (281.6 to 268.8) is still ramping, which is why the median is not
trusted.

The change was reverted rather than kept on a structural argument. Recording it
here keeps the next attempt from re-running the same experiment without fixing
the measurement first: interleave arms, discard the first run, and read clocks
before recording.

### Stage close

Accepted for the decode-overhead stage: islands 2 and 3 (`0088`, `0089`), the
verify-shape key (`0090`), the phase timers (`0091`, `0092`). Measured at steady
clocks with a discarded warm-up, the off-mode arm is 6.8-9.3 % faster than no
graphs across sessions and the three-draft arm 1.9 %. The remaining gap to
`100.39` tok/s is not launch overhead: the verified accounting leaves about
1.6 ms/token of in-forward launch gaps, worth under 2.5 % each for attention
capture (2.3 %, three kernel signatures) and readback trimming (0.2 ms/token).

On-device selection was measured and dropped at 0.15 ms/token. The next stage
should target kernel time, not host overhead.

### Weight-traffic accounting: where decode actually reads

`0093` counts resolved weight bytes at the fused Bonsai entry and at the unfused
PTQ1_0 entry. One ordinary prompt decodes 24 tokens and reports:

    decode traffic: PTQ 0.00 GB, fused 19.35 GB -> 0.81 GB/token

A probe that also counted the Bonsai Q4_0 entry changed nothing, so **neither**
Bonsai-specific entry runs during decode. Both paths exist, but decode takes the
generic fallback at the end of `qwen4_graph_gemv`, `qwen4_gemv_rows`. That is
where the remaining 87 % of the 6.23 GB per token flows.

Consequences for the kernel-time stage:

- the 829 GB/s roofline figure is still valid as total traffic over time, but it
  cannot yet be attributed to a kernel, so item 2 has no target;
- the accounting belongs in `qwen4_gemv_rows`, derived from the weight tensor's
  type and dimensions rather than from a per-entry constant;
- only after that number lands near 6.2 GB/token does per-family GB/s mean
  anything, and only then does item 2 choose between the fused path and the
  generic product.

Method note: the two failed attempts in this item both edited several files by
pattern match, kept building, and produced no change at runtime. The attempts
that worked edited one site and printed once. Keep that.

### The roofline premise was wrong: decode reads 0.81 GB per token

`0093` counted weight bytes at the Bonsai-specific entries and reported 0.81
GB/token for the fused path with zero elsewhere. `0094` adds the generic path and
the arms now agree:

| Arm | unfused PTQ | fused | generic | per token |
|---|---:|---:|---:|---:|
| MMQ on | 0.00 GB | 19.35 GB | 0.00 GB | 0.81 GB |
| MMQ off | 19.35 GB | 0.00 GB | 19.35 GB | 0.81 GB |

So a token reads 0.81 GB, not the 6.23 GB of the model file: Bonsai 2.5 routes
experts and only the selected ones are read. At 11.5 ms/token the achieved
bandwidth is about 70 GB/s, seven percent of the 3090's peak.

This voids the roofline analysis the kernel-time spec was written on. The
"829 GB/s, 88 % of peak" figure was file size over product time. The real ceiling
is not bandwidth: `100.39` tok/s is 81 GB/s of traffic, so the target is reachable
without touching the memory wall. The budget is latency and occupancy on small
routed matvecs, and the first question is why a 0.81 GB token takes 11.5 ms when
400 GB/s would make it 2.0 ms.

### Corrected accounting: 5.37 GB per token at 439 GB/s

The 0.81 GB/token reading was an instrumentation artifact: the counters sit in
the per-call wrapper, and captured decode graphs bypass it on replay. With
`DS4_CUDA_DECODE_GRAPHS=0`, every launch is counted:

| Measure | Per token |
|---|---:|
| PTQ1_0 product weights | 4.61 GB |
| All accounted weights | 5.37 GB |
| Decode | 12.2 ms |
| Achieved bandwidth | 439 GB/s (47 % of peak) |
| Product only | 377 GB/s |

The model is dense: 65 blocks, 5120 wide, 17408 feed-forward. The original
roofline therefore stands: 5.37 GB/token, a 5.7 ms floor at peak, and `100.39`
tok/s needs 539 GB/s (58 % of peak). The product runs at 377 GB/s, so the gap to
target is about 12 % of bandwidth, not the order of magnitude the sparse reading
suggested.

Method note for future accounting: measure with graphs off, or count bytes at
capture and multiply by replays.

### Corrected again: 28-byte blocks, product at 77 % of peak

`0097` fixed the counters: `block_ptq1_0` is 28 bytes per 128 values, and my
accounting used 24, so every bandwidth figure was 14 % low. The size now comes
from the shared layout rather than a repeated literal - `sizeof(block_ptq1_0)` at
the product launch site and `tensor_nbytes`, which reads the gguf type table, on
the generic projection path - so the two sites cannot drift apart again.

| Measure | Corrected |
|---|---:|
| Product weights per token | 5.38 GB |
| All weights per token | 6.26 GB |
| Product bandwidth | 717 GB/s (77 % of peak) |
| Whole-token bandwidth | 528 GB/s (56 % of peak) |

The product is therefore close to memory-bound already: at the 3090's peak it
could only reach 5.75 ms from 7.50, so under 1 ms of headroom. The inefficiency
is in the other families, which move 0.79 GB at about 300 GB/s, and in the 1.25
ms of launch gaps that remain with graphs on. The per-token product figures in
this section do not survive the instrumentation check below; the family and total
readings do.

Reusable tool from this item: `DS4_PTQ1_BW_PROBE=1 tests/test_cuda_q8_0_gemv`
times the real decode shapes with device-resident weights - 625 GB/s for the
large projections, 465 for 5120x5120 - in seconds rather than a model run.

### Instrumentation defect: the product counter was read cumulatively

Both corrections above divide a counter by one prompt's decode time and token
count. The launch-site counter added in `0095` was read after decode with no
baseline, so its value covered everything the process had launched: the prompt's
own prefill, every earlier prompt in the same run, and, with MTP on, the draft
forwards. Dividing that by the last prompt's tokens and milliseconds does not
give a per-token or a per-second figure. `0095` now snapshots the counter before
decode and reports the delta.

Withdrawn until re-measured with the corrected harness:

| Figure | Source | Status |
|---|---|---|
| 4.61 GB product weights per token, product at 377 GB/s | cumulative counter | withdrawn |
| 5.38 GB product weights per token, product at 717 GB/s (77 % of peak) | cumulative counter | withdrawn |
| 5.75 ms product floor at peak, under 1 ms of headroom | derived from 5.38 GB | withdrawn |
| 0.79 GB per token in the other families at about 300 GB/s | derived from 5.38 GB | withdrawn |

The family deltas do come from counters snapshotted before decode, so the 19.35
GB one-prompt readings, the 0.81 GB/token family figure and the 6.26 GB
all-family total for the MMQ-on arm stand, as does the conclusion that a token
reads about the model's own dense size. What is open again is how that traffic
splits between the PTQ1_0 product and the other families, and therefore whether
the product is already memory-bound. The withdrawn figures also do not close
against each other (`6.26 - 5.38 = 0.88`, not `0.79`), which is a second sign
that the two paths were not measured the same way.

`0095` also drops the summed total. With MMQ off the generic projection path and
the unfused PTQ1_0 entry record the same weight read, so adding the three
families counts that traffic twice. The harness prints the families without
summing them, and takes GB/token and GB/s from the launch site, the only counter
that sees each product launch exactly once.

### The verify arm's 4-row product is the bottleneck, not launch overhead

`DS4_PTQ1_BW_PROBE` on the real shapes, device weights, 100 calls per shape:

| Shape | N=1 | N=4 |
|---|---:|---:|
| ffn gate/up 17408x5120 | 621 GB/s | 566 GB/s |
| ffn down 5120x17408 | 629 GB/s | 370 GB/s |

The wide-row projection loses 41 % of its bandwidth at four rows, which is why a
verify pass costs 21 ms against 11.2 ms for a single-row step. The cause is
geometric: `<4,4>` is chosen for four rows, and with K = 17408 shared memory
allows only four output rows per CTA, so a CTA reads 15.2 KB of weights against
roughly 70 KB of activations - the opposite ratio from the single-row case, where
a CTA covers 16 rows.

Raising the shared-memory budget makes it worse (8192: 308 GB/s, 12288: 341 GB/s)
because the partials array grows with the rows it is meant to amortise. The fix
is to keep partial sums in registers with one warp per row, which removes shared
memory from the row-count limit.

Ruled out along the way: rows per CTA, threads per CTA, two items in flight per
thread, shared-memory budget, and folding the residual add into island 2 (re-
measured under the clean protocol: 277.0 vs 273.6 ms, overlapping lists).

### Chunked partials: tried, does not beat the tuned geometry

The documented fix for the four-row collapse was to stop letting shared memory
cap rows per CTA, by storing one partial per row and block group instead of per
row and block. Implemented and measured on the probe:

| Geometry | gate/up N1 | gate/up N4 | down N1 | down N4 |
|---|---:|---:|---:|---:|
| baseline (per-block partials) | 621 | 566 | 629 | 370 |
| chunked, 32 rows, 32 groups | 570 | 428 | 624 | **424** |
| chunked, 16 rows, 32 groups | 570 | 428 | 624 | 424 |
| hybrid (legacy where rpc >= 8) | 611 | 450 | 611 | 414 |

Chunking lifts the starved case (down N4: 370 to 424) but loses more on the
shape that was healthy (gate/up N4: 566 to 450), even in the hybrid form where
the legacy geometry should have been reproduced exactly. The extra register
accumulator changes code generation enough to cost occupancy, so the trade is
net negative and it was reverted.

The gate that caught a real hazard: chunking made shapes fit that had
previously fallen back, which `test_cuda_q8_0_gemv` detected as "graph holds 2
kernels, want 3". The shape predicate now stays on the pre-chunking geometry, so
making the kernel fit more shapes cannot silently reroute them - worth keeping
in mind for the next attempt.

What is left is the design the numbers point at: one warp per output row,
accumulating every block in registers and reducing with shuffles, so there is no
per-block partial array at all. That is a rewrite of the kernel rather than a
parameterisation of it, and it is the next piece of work.

### Warp-per-row: measured, slower, and it disproves the earlier explanation

The chunking result was read as "shared memory starves the CTA of output rows",
so the next attempt removed shared memory entirely: one warp per output row, each
lane walking a strided slice of the blocks, summing in registers and finishing
with a shuffle reduction. Eight rows per CTA, no partial array at all.

| Shape | baseline | warp-per-row |
|---|---:|---:|
| gate/up N1 | 626 GB/s | 598 GB/s |
| gate/up N4 | 529 GB/s | 348 GB/s |
| down N1 | 627 GB/s | 522 GB/s |
| down N4 | 371 GB/s | 312 GB/s |

Slower on every shape, including the starved wide-row case it was written for.
So rows per CTA is **not** the dominant cause of the four-row collapse, contrary
to what `d89f727` recorded. The corrected reading of the evidence:

- fewer rows per item is worse (`<4,2>` 329, `<4,1>` 226 against `<4,4>` 370), so
  sharing one activation read across four rows is worth a lot;
- more rows per CTA without that sharing is also worse (warp-per-row 312);
- the one variable that improved anything was chunking, which barely moved the
  numerator and cost the healthy shape.

What all of this points at is register pressure inside the four-row, four-token
block dot: sixteen accumulators plus the block decode state per thread. That is
why every attempt to buy more parallelism pays for it in occupancy.

### Honest position on the remaining gap

Four structural attempts have now been measured and rejected: parameter sweeps,
chunked partials, hybrid geometry, and warp-per-row. The device-resident probe
puts the single-row product at 621-629 GB/s and the wide-row four-token case at
370-424 GB/s, and the alterations that would fix the second make the first worse.
(The 77 % single-row figure quoted earlier is the withdrawn cumulative reading;
see the instrumentation defect above.) Closing the remaining gap therefore needs
a different kernel family - a ternary product that keeps fewer live accumulators
per thread, or tensor-core arithmetic through the same packing - rather than
another change to this one.

### Why the transform producer is not the next win

Instrumenting the projection call site showed 2406 of 4096 calls repeat the
previous activation, so sharing one transform across the projections that consume
it would remove about 59 % of those launches. That number came from a graphs-off
trace, where each launch costs its full 2.6 us. With graphs on the FFN transform
already runs inside a captured island, so the saving is a fraction of the 1.14 ms
the trace suggested - and it would need new produce/product entries plus a cache
in the forward, since the fused entry builds its Q8 buffer and consumes it in the
same launch.

Recorded rather than built: it is a plausible 2-4 %, not the 12 % the off arm
needs, and it does not touch the mechanism the four kernel experiments identified.

### The attention island is exactly neutral, and the machine drifted 5 %

Decode island 4 captured the gated-attention block (prep, short attention, output
projection) with the position read from a device scalar, which needed `pos_dev`
plumbing through three kernels and two new backend entries. Interleaved A/B, five
runs per arm, same warm artifact cache:

| Arm | runs (ms) | median |
|---|---|---:|
| A, no island | 282.9 281.9 283.8 281.6 282.6 | 282.6 |
| B, island 4 | 282.8 282.1 282.6 283.6 282.5 | 282.6 |

Identical to a tenth of a millisecond, with token mismatches zero in both. Three
kernels per layer do not pay for a replay call. Reverted: it is complexity with no
measured benefit.

Two lessons worth keeping:

- **A single sample cannot judge these changes.** An earlier single run of the
  island read 288.6 ms against a 269.4 ms baseline sample and looked like a 7 %
  regression; interleaved, the difference is zero. Only interleaved medians decide.
- **The machine moved under the whole session.** The same baseline binary measures
  269-275 ms early in the session and 281-284 ms now, about 5 %, which is larger
  than every remaining single optimization. Absolute comparisons across time are
  not evidence here.

## 19. Stage 0 Metal closure on Apple M6

Status: **Metal reference cells captured; unrelated CUDA/raw-logit gates remain
blocked.** This section supersedes the earlier Metal-unavailable statements. No
recorded CUDA observation or auxiliary CUDA PQ2_0 comparison was changed.

The reference runtime is PrismML `41c86f7d6d0ab27c5d0529958d7ee7aa3091309f`,
built on a Mac mini with Apple M6, 16 GB unified memory and macOS 27.2.1
(26B131), using Apple clang 21.0.0 (`clang-2100.4.1.1`), macOS SDK 27.2 and
CMake 4.5.0. The build flags are `-DCMAKE_BUILD_TYPE=Release`,
`-DGGML_METAL=ON`, `-DGGML_METAL_EMBED_LIBRARY=ON`, `-DGGML_NATIVE=OFF` and
`-DLLAMA_BUILD_TESTS=OFF`. Capture environments set `GGML_METAL_PQ2_COEF=1`,
`LLAMA_MTP_PREFILL_LEAN=1` and `GGML_METAL_SSM_CONV_ROWS=1`. Stock llama.cpp
`a9d27ac693ff0a1d3cba449c912c2b891904a4c7` was also built for Metal. Both builds
and all raw payloads live under `~/work/bonsai25-metal-evidence`.

All captures used `ctx=8192`, temperature 0, seed 1, 24 generated tokens,
`n_probs=5`, `cache_prompt=false` and `return_tokens=true`. MTP-on used
`--spec-type draft-mtp --spec-draft-n-max 1 --spec-draft-p-min 0.6`; MTP-off
used `--spec-type none`. The exact server commands and request payloads are in
`tests/e2e/bonsai25/reference.json`; raw response files and server logs are in
the evidence directory's `captures/` subdirectory.

### Metal PQ2_0 reference

| Prompt | MTP | Prefill tok/s | Decode tok/s | Offered | Accepted | Final RSS MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ordinary | off | 82.58 | 15.52 | 0 | 0 | 7778.9 |
| xhigh | off | 157.03 | 15.72 | 0 | 0 | 7788.0 |
| medium | off | 95.27 | 15.76 | 0 | 0 | 8095.0 |
| native-tool | off | 203.29 | 15.67 | 0 | 0 | 8403.4 |
| multi-turn | off | 164.45 | 15.75 | 0 | 0 | 8572.3 |
| ordinary | on | 96.01 | 23.07 | 13 | 10 | 8474.9 |
| xhigh | on | 161.27 | 24.72 | 11 | 10 | 8481.5 |
| medium | on | 94.92 | 25.00 | 12 | 10 | 8787.6 |
| native-tool | on | 206.60 | 24.82 | 10 | 10 | 9121.9 |
| multi-turn | on | 163.73 | 27.01 | 11 | 11 | 8646.0 |

Every off and on run returned 24 token ids. On/off token ids are identical for
each prompt, and every on run has nonzero offered and accepted drafts. The five
new PQ2_0 Metal-off comparisons have zero mismatches against the recorded
PrismML Q2_0 baseline. Their worst absolute selected-log-probability delta is
0.042553 and worst first-token relative delta is 0.018795, below the existing
0.120/0.066 bounds. `q2_0_vs_default_packing.max_token_mismatches` is therefore
frozen at 0; the numeric bounds were not relaxed.

PrismML Q2_0 Metal-off and stock Q2_0 Metal-off also passed all five captures.
Their respective peak RSS values were 6984.9 MiB and 9161.6 MiB. Their token ids
matched the recorded PrismML Q2_0 baseline at every position. The worst
absolute deltas were 0.042680 and 0.042949 respectively, within the existing
stock/PrismML tolerance. These are new reference observations, not native ds4
results. Speeds are informative only on this shared host.

The run matrix now has 7 captured cells, 0 partial, 1 blocked and 4
not-applicable. Closed gates are `metal-live-reference`,
`pq2-mtp-off-token-ids`, `pq2-mtp-on-run`, `stock-q2_0-mtp-off-run`,
`prism-q2_0-mtp-off-run` and `packing-token-equivalence`. Still blocked:
`raw-selected-logits-unavailable`, `prism-ptq1_0-mtp-off-run`,
`prism-cccl-v3.4.3-testing-build` and `consumer-cuda-profile`.
`reference_acceptance.complete` remains false.

The contract now carries both the unchanged auxiliary CUDA PQ2_0 comparisons
and separate Metal comparisons. Positive validation requires an executed Metal
identity, complete Metal runs, matching Metal candidate values and token ids.
TDD evidence: after adding the captures and new expectations, the old contract
produced `50 failed, 6 passed`; after the validator changes and correction of
two test-matrix counts, `pytest tests/e2e/model_free/test_bonsai25_corpus.py -q`
passed all 56 tests.

## 20. Task 3 Q2_0 graph on Metal

*Sections 20–24 preserve the original validation tree's patch numbers and
30-patch series size. The current 112-patch series exports this Metal work as
`0075`-`0078`, with follow-ups in `0079`-`0090`. Packing diagnostic strings
quoted in earlier sections predate `0083`'s rewording.*

Status: **pass on the focused and reconstructed SDK 15 builds.** Native commit
`9dffe16edadf8897caeed77ebabc49014e1eebfe` exports patch 0027
`Add the Bonsai 2.5 Q2_0 Metal graph`; the reconstructed head is
`2dc5ececa5ec0e3edadad729562df005b580cf6f`.

The Metal transform supports the normalized forward/inverse Hadamard and sign
order, the GDN value-head permutation and in-place embedding inversion. The
group-64 Q2_0 product covers one-, two-, four-, eight- and nine-token tests.
Shape, permutation, sign-table, activation/output buffer, overflow and mapped
weight range checks run before dispatch. The shared MTP staging symbol remains
an explicit refusal and Metal MTP capability remains off; adding that stub also
fixes the inherited SDK 15 link failure
`Undefined symbols: _ds4_gpu_bonsai25_mtp_stage_tensor`.

Focused and reconstructed commands:

```bash
make -C .ds4/tree test-bonsai25-metal test-bonsai25-host
make -C .ds4/tree test-qwen35-graph test-qwen35-oracle
make -C .ds4/tree tests/test_bonsai25_live
uv run --frozen bash tools/ds4-check.sh --model qwen35 --build --backend metal
make -C .ds4/check/qwen35 test-bonsai25-metal test-bonsai25-host
make -C .ds4/check/qwen35 test-qwen35-graph test-qwen35-oracle
```

All passed. The oracle reports zero butterfly/matrix difference on the tiny
Bonsai graph and nonzero wrong-sign/wrong-direction fault deltas. Qwen graph,
batch, verify and oracle regressions pass. The Metal device log reports
`tensor_matmul=off` on SDK 15.

The live command ran from the native tree so its relative `metal/*.metal`
sources resolve; two initial invocations from the repository root failed before
model load with `Metal source metal/flash_attn.metal not found`. The corrected
focused and reconstructed runs both passed all five prompts at temperature 0
with the pinned Q2_0 hash, zero token mismatches and worst absolute/relative
selected-log-probability deltas 0.043371/0.018675 against bounds
0.097/0.053. MTP was off and no draft/verify calls occurred.

The existing live harness uses `ctx=4096` (smaller than the requested initial
8192); this inherited code/plan difference was not treated as a gate change.
The reconstructed run took 567.12 s. `/usr/bin/time -l` reported maximum host
RSS 1326923776 bytes and peak memory footprint 1832896504 bytes; ds4 reported
7.36 GiB resident model + 0.25 GiB KV + 1.09 GiB buffers = 8.70 GiB planned.
Decode was about 4.07 tokens/s. Prefill by prompt was 0.106, 0.113, 0.110,
0.129 and 0.107 tokens/s respectively. These are informative unoptimized
numbers on the shared host, not a performance gate.

TDD evidence is in the external evidence log set: the new target first failed
at link because the Metal transform/Q2_0 symbols were absent. Shader compile
failures and the intermediate grouped-inverse test error are preserved in
`task3-metal-green-*.log`; the latter was a test bug that applied one 6144-wide
inverse instead of six 1024-wide blocks and was fixed before the passing run.

## 21. Task 5 PQ2_0 Metal products and ordinary decoding

Status: **pass with MTP off on focused and reconstructed SDK 15 builds.** Native
commit `7bc2577c48de090d3259d6ab46f1a093edc774a8` exports patch 0028
`Add Bonsai 2.5 PQ2_0 Metal weight products`; reconstructed head
`41d349546b10c9248eef7088e18fb4b954ce1e92`.

The existing independent host oracle already covers recorded PrismML packed
bytes and dequantized weights, zero/sign levels, K=5120/17408, row widths
1/2/4/8/31/32/33, malformed geometry, short buffers, overflowing sizes and
wrong-group/wrong-sign fault injections. The Metal suite now runs the same
width matrix and a recorded PQ2_0 row against that oracle. The shared Metal
two-bit kernel takes explicit group geometry (64/18 for Q2_0, 128/34 for PQ2_0),
so a wrong group cannot silently reuse Q2_0 decoding. All host, Metal, Qwen
graph and oracle targets pass. Real Q2_0/PQ2_0/PTQ1_0 metadata checks also pass,
including fingerprint, template and unclamped `context_length=262144`.

The first PQ2_0 live attempt failed before generation with
`qwen4 reference: unsupported tensor type`; adding the group-128 latent-row
decoder fixed that specific RED case. The exact pinned PQ2_0 artifact then
passed 5/5 prompts with MTP off on both native and reconstructed trees. Both
runs have zero token mismatches and worst absolute/relative deltas
0.003115/0.004094 against 0.120/0.066. No Q2_0 fallback or draft/verify call
occurred. The reconstructed run used `ctx=4096`, took 606.77 s, and reported
maximum host RSS 1329184768 bytes, peak memory footprint 1837451232 bytes and
6.97 GiB resident model + 0.25 GiB KV + 1.09 GiB buffers = 8.31 GiB planned.
Decode was about 2.36 tokens/s; prefill ranged from 0.101 to 0.125 tokens/s.
These are informative unoptimized shared-host results.

The reference harness was updated for the Stage 0 closure: both product
packings require the frozen numeric zero token-mismatch field, and malformed,
null, negative, fractional, non-finite or relaxed values fail before engine
open. Its synthetic self-test passes. This also let the RF5 run reach native
dispatch validation instead of stopping at the obsolete unfrozen-token guard.
The pinned PTQ1_0 artifact exits 2 on Metal with
`unsupported embedding or output head type 143 (the Bonsai 2.5 PTQ1_0 CUDA
packing has no dispatch in this build)` on both trees. No Q2_0/PQ2_0 fallback
or session was created.

## 22. Task 7 built-in MTP on Metal

Status: **pass on focused and reconstructed SDK 15 builds.** Native commit
`13586189c62cb02dadb582cc746ca819cba587fc` exports patch 0029
`Add Bonsai 2.5 built-in MTP on Metal`; reconstructed head
`1247f6d529744915db19557892a982d5e667c5b1`.

Metal now exposes the existing built-in NextN/MTP ABI and implements the
enorm/hnorm staging kernel. The PQ2_0 products serve draft and target graphs.
Shared lifecycle fixes open a command batch before catch-up/handoff copies and
synchronize after argmax instead of double-ending a completed Metal batch.
`builtin_mtp_forward_rows` also propagates its accumulated `ok` result instead
of hiding a failed stage behind a successful command wait.

The real-model Metal device suite passes AUTO defaults `1/0.6`; verify rows
2/3/4/8; full, partial and zero acceptance; mismatch replacement; serial-path
detection; off/on token equality; short continuation sync; off→on after a prompt
and after plain generation; RF3 snapshot round-trip; and eight open-verify
atomic refusals with unchanged continued generation. Its off/on case reports
18 offered, 8 accepted, 10 discarded, 24 verified rows, `max_rows=4` and
`serial_calls=0`. The full reconstructed device run took 323.16 s and recorded
a 20661533744-byte peak memory footprint; the native log records ctx=4096 and
8.31 GiB planned model/KV/buffer memory.

All host, transform/product, qwen35 verify, DFlash and qwen35 oracle targets
pass on both trees. The live harness now uses the resolved cap rather than
hard-coding three drafts, reports all counters and requires nonzero offered and
accepted drafts plus multi-row dispatch with no serial fallback.

Focused and reconstructed PQ2_0 AUTO runs both pass 5/5 prompts with token ids
identical to the MTP-off reference. Aggregate counters are 179 offered, 154
accepted, 25 discarded tails, 206 committed/verify blocks, 385 verified rows,
`max_rows=2`, `serial_calls=0`. Worst absolute/relative deltas remain
0.003115/0.004094. The reconstructed run took 601.12 s at ctx=4096, with maximum
host RSS 1391755264 bytes and peak memory footprint 2053851200 bytes. Decode
ranged from about 3.0 to 3.4 tokens/s and prefill from 0.103 to 0.116 tokens/s;
informative only on the shared host.

The intermediate RED sequence is preserved in `task7-*.log`: the positive host
capability assertion failed before implementation; the staging oracle failed
before the Metal kernel; real-model runs then exposed the copy-batch and
argmax-synchronization lifecycle defects described above. The final runs
contain no diagnostic trace instrumentation.

## 23. Task 10 Metal adoption and SDK 26

Status: **Metal functional adoption and the pinned Qwen Metal live regression
both pass on the Mac Studio.**

The Satyrn live matrix ran against the exact PQ2_0 artifact at `ctx=8192` with
the `metal-demo-default` `1/0.6` policy. All six tests passed in 3457.64 s:
ordinary text, xhigh and medium reasoning effort, native tool call, multi-turn,
sampling overrides plus forced think-budget closing, and the combined
`/mtp`/`/new`/`/switch`/fork/state round-trip test. The last includes a real
save/switch continuation equality check, DFlash refusal without state mutation,
off/on reactivation and increasing native offered/accepted counters. Maximum
host RSS was 2111537152 bytes; ds4 recorded 6.97 GiB resident model + 0.50 GiB
KV + 1.09 GiB buffers = 8.56 GiB planned.

Two harness defects were found and fixed with regression evidence. First, the
controller called DFlash `set_verify_mode(0)` after enabling native MTP. A
model-free test failed with `native.verify_modes == [0]` before the controller
stopped issuing that call on MTP ON, and Satyrn ordinary live then passed.
Second, the live fixture now accepts an explicit positive `BONSAI25_CONTEXT`,
recorded in native identity output. The initial all-file run failed all six
models tests: the first five showed
`ds4_session_builtin_mtp_verify: Bonsai 2.5 built-in MTP target verification
failed`, and the lifecycle case was poisoned by the same defect. The complete
output is preserved in `task10-satyrn-live-2.log`; the passing output is
`task10-satyrn-live-fixed.log`.

For SDK 26, an uncommitted local override changed only `apple-sdk_15` to
`apple-sdk_26` during the build and was reverted afterward. The build, Bonsai
host/Metal/MTP host targets, full Metal MTP device suite and one AUTO ordinary
live parity run all pass. Runtime logs report `Metal 4 tensor API enabled`,
`tensor_matmul=on`; the source selects `MTLLanguageVersion4_0` on that SDK.
The device suite passed all acceptance/RF3/refusal checks in 325.75 s. The
ordinary live run passed with 13 offered, 10 accepted, 3 discarded, 14 verify
calls over 27 rows, `max_rows=2`, zero token mismatches and deltas
0.001530/0.000457. It took 86.90 s and recorded maximum RSS 1346535424 bytes.
SDK 15 remains the primary gate with Metal language 3.2 and
`tensor_matmul=off`.

The exact deferred Qwen command on the Mac Studio was:

```bash
export SATYRN_TEST_MODEL="$HOME/models/Qwen3.8-27B-Q4_K_M.gguf"
export SATYRN_TEST_DRAFTER="$HOME/models/dflash-Qwen3.8-27B-Q4_0.gguf"
export SATYRN_TEST_LIB="$PWD/.ds4/live-metal/libds4.dylib"
export SATYRN_TEST_DS4_SRC="$PWD/.ds4/tree"
devenv shell -- uv run --frozen pytest tests/e2e/live -q
```

Run from the repository root with the native library rebuilt on that host on an
Apple M4 Max with 36 GiB. The pinned hashes matched the recorded targets. The
first run reported 20 passed, 6 skipped and 2 failed; both failures predate the
Metal commits.

One test asserted eight Satyrn bindings while the branch has nineteen, and
`41227e6` corrected the count. The other failed with
`error: model response ended with max_tokens` on the first prompt after
`/switch`. Instrumenting that round showed the 256-token stream is a byte-exact
prefix of the 326-token stream the same prompt produces with a larger cap: the
restored state is sound and the model spends about 330 reasoning tokens before
it answers. `b86a4de` keeps the prompt unchanged and raises only that round's
cap to 512, so hitting the cap still fails the round. A reworded, shorter
prompt also passed, but it changed what the round asked and was rejected.

The suite then reported 22 passed and 6 skipped in 274.25 s, where the skips
are the Bonsai matrix that requires `BONSAI25_*`. The `harness_tui` round was
also repeated three times at the raised cap before the full run.

## 24. Task 12 Metal requirement audit

The final Metal audit maps the review-focus requirements to executable
evidence, rather than inferring support from a successful model open:

| Requirement | Metal evidence |
| --- | --- |
| RF1 malformed tensors / layouts | Host fingerprint, NextN inventory, type/shape/stride/overflow and allocation tests; Metal transform/PQ2_0 short-buffer, bad-group, short-map and overflow refusals before dispatch |
| RF2 batch boundaries | Transform rows 1/2/4; PQ2_0 widths 1/2/4/8/31/32/33 at K=128/5120/17408; real MTP verify rows 2/3/4/8; AUTO live two-row proof |
| RF3 state integrity | Native snapshot round-trip and eight atomic open-verify refusals with continued-generation equality; Satyrn save/switch/fork/off-on matrix |
| RF4 decode policy | Host OFF/AUTO/ON, plain-head, invalid cap and p-min cases; live `/mtp`, off/on reactivation and atomic Bonsai+DFlash refusal |
| RF5 wrong artifact/backend | Full SHA-256 checks on every live input; PTQ1_0 on Metal exits 2 with the explicit CUDA-packing error; no Q2_0 fallback |

The pinned Qwen live regression now passes on the Mac Studio. CUDA-only
reference gates, raw selected logits and the pinned CCCL testing-build
execution remain separately blocked as section 19 records, and the mandatory
datacenter/Blackwell CUDA AUTO live gate is still pending matching hardware, so
the design stays `In review` rather than `Implemented`.

Final commands and their output are listed with the review evidence. The native
series reconstructs at 30 patches after the folded review fixes. After those
patches the same gates were re-executed: the device suite took 323.31 s, the
AUTO live run 600.05 s, and the Satyrn matrix 3459.75 s, with identical
counters. The external `REPORT.md` records these values.

The local `0030`/`0031` fix-up pair was folded before publication. Patch `0030`
now contains both the contract correction and the cache-position fix, with no
broken intermediate patch in the branch history. The fold preserved the native
and outer trees byte-for-byte before updating the patch counts.

Documentation-only changes use the complete static gate and direct `git diff
--check`; no tests were added to assert prose.

## 25. Review authority and remaining owner decision

Whole-branch review found that inherited commit `f5916bd` removed the mandatory
datacenter/Blackwell live run for unmodified CUDA AUTO `3/0.1` from the design
and Task 11 plan, leaving the native consumer `3/0` run plus a configuration
test. That is a gate change, and no owner approval is recorded. The Metal work
does not hide or endorse that change: the CUDA adoption claim remains scoped to
the recorded gates, and the owner must decide whether to accept the inherited
design revision or require the live datacenter/Blackwell run before merge. No
CUDA value or gate was changed by the Metal commits.

The owner has now rejected the gate deletion. The unmodified datacenter/
Blackwell `3/0.1` native and Satyrn live runs are restored as mandatory and are
**pending** on matching hardware. The existing consumer/Ampere `3/0` evidence
remains valid; no full-support claim is made before both profiles pass.

The same review verified that the current report no longer treats the
reference-only `consumer-cuda-profile` blocker as a contradiction with native
CUDA consumer acceptance. The Qwen Metal regression has passed on the Mac
Studio; the restored datacenter/Blackwell CUDA gate remains pending as described
above.

## 26. Bonsai Metal prefill tiling

*Sections 26–27 preserve the original PR52 patch numbers and export counts.
The current 112-patch series maps `0031`-`0033` to `0087`-`0089`, with shared
validation in `0090`; the original `0034` fp16 experiment was removed during
review rather than relaxing the recorded tolerance. The older 31 and 33 patch
counts below refer to the pre-merge tree. The shipped Q2_0 and PQ2_0 paths keep
their existing `2e-4` and `3e-4` synthetic oracles respectively. The opt-in
rounded TensorOps mode from patch `0101` is off by default. In that mode only,
the sparse cancellation case is checked against `5e-4`, a `2^-11` worst case;
its acceptance is pending human review (see `tests/e2e/README.md`). Throughput and
live parity were recorded on the
pre-merge 34-patch tree.*

Status: **passing, measured on the M6; Studio comparison blocked on the model.**

The dense Q2_0/PQ2_0 Metal path reached only a batched GEMV: four output rows
and eight token columns per threadgroup, eight scalar FP32 accumulators, no
simdgroup matrix operation. The dense-mm branch in `qwen4_gemv_rows` admits
F32, F16 and BF16 for larger batches, and the Q8 branch admits Q8_0, so Q2_0/PQ2_0 fell through the
terminal type switch. The host already batched prefill into one
`qwen4_graph_forward_tokens` call per 2048-token chunk; the kernel, not the
host, was the per-token bottleneck.

Patch 0031 adds Q2_0 group-64 and PQ2_0 group-128 block dequantizers and
instantiates the generic `kernel_mul_mm` template for both, with all-float
operands so no fp16 rounding is introduced where the scalar kernel had none.
Prefill batches larger than eight tokens route to the tiled kernels; decode
and two/three-row verification keep the existing kernel. The tiled entries
refuse `n_tokens <= 8`, which is what makes the routing seam testable from the
GPU-only test surface. No CUDA source and no recorded reference value changed.

### Measured throughput

Identical script, fresh process, `ctx=8192`, 122-token prompt, eight output
tokens, PQ2_0 artifact on the M6 Mac mini with 16 GiB:

| Run | Load (s) | TTFT (s) | Round (s) | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Before | 0.413 | 113.908 | 116.141 | 1.071 | 3.584 |
| After | 2.371 | 2.632 | 4.871 | 46.360 | 3.572 |

Prefill improved by about 43x. Decode is unchanged by design: `n_tok <= 8`
still uses the scalar kernel. An isolated 512-token by 5120-by-5120 product on
the same host measured 0.008 s tiled against 0.356 s for the previous batched
GEMV after warmup.

The end-to-end agent command (`satyrn-agent --non-interactive --prompt ...`)
now finishes in 40.99 s instead of exceeding fifteen minutes, because the
harness's several-thousand-token system prompt is the dominant cost. It still
ends with `model response ended with max_tokens` at the requested 64 output
tokens, which is the expected terminal reason for that cap, not a failure.

### Gates after the change

- `tests/test_bonsai25_metal`: pass, including the new tiled oracle cases at
  T = 9/31/32/33, K = 1024/5120/17408 for Q2_0 and K = 128/5120/17408 for
  PQ2_0, plus refusal cases for null buffers, zero shapes, short buffers,
  overflowing offset/shape, wrong block widths, and `T <= 8` for both entries.
- `tests/test_bonsai25_mtp_metal`: all checks pass, including the RF3 snapshot
  round-trip, the eight open-verify refusals, and off/on reactivation.
- Pinned live harness at `ctx=4096`: 5/5 prompts pass, zero token mismatches,
  worst deltas 0.003116 absolute and 0.004030 relative, inside the recorded
  0.12/0.066 tolerance. Prefill per prompt is now 0.87/1.24/0.83/4.01/1.23 s.
- Satyrn Bonsai live acceptance at `ctx=8192`: 6 passed in 173.26 s.
- `tools/ds4-export.sh` regenerated the series as 31 patches and
  `tools/ds4-sync.sh --model qwen35` reconstructed an identical tree.

These are informational throughput numbers on a shared host, not a performance
gate. The Mac Studio comparison is blocked because the Bonsai artifact is not
present there yet.

## 27. Bonsai Metal decode coefficients

Status: **passing on the M6; decode improved but still behind llama.cpp.**

The scalar Bonsai decode kernel multiplied each decoded weight into eight
independent accumulators, re-reading activations per row and per token. Patch
0033 replaces that with the base-4 coefficient collapse used by the pinned
PrismML llama.cpp PQ2_0 decode: each 16-activation group becomes one group sum
plus sixteen coefficients once, and each weight row is then a sign-weighted sum
of those coefficients. The arithmetic identity is unchanged and activations
stay fp32; no fp16 rounding is introduced.

`DS4_BONSAI25_COEFF_OFF=1` restores the scalar kernel for A/B comparison.
Prefill routing from patch 0031 is untouched.

Patch `0102` adds a single-token PQ2_0 kernel with four weight rows per SIMD
group, on by default; `DS4_BONSAI25_PQ2_SINGLE_OFF=1` restores the coefficient
kernel. On the M5 Max, MTP-off decode rose from 11.6 to about 41.6 tok/s. The
live corpus keeps the same tokens and 53 of 59 drafts. Its worst absolute
log-prob delta is 0.003175, against 0.003176 before, because log-probs differ
from the coefficient kernel by about 1e-6 to 1e-5. See `tests/e2e/README.md`.
Patch `0103` moves 1024-wide transforms to a register kernel that gives the
same bits; `DS4_BONSAI25_XFORM_FAST_OFF=1` restores the generic kernel. It made
compensated prefill 3.0% to 4.3% faster and left live output unchanged.
Patch `0104` makes the four-row-per-SIMD-group two-token verify kernel the
built-in MTP default; `DS4_BONSAI25_VERIFY2_ROWS=0` restores the generic
coefficient kernel and `=2` selects two rows per SIMD group. The verify
kernels are not bit-identical to the generic kernel. On the M5 Max live corpus
the default keeps the same tokens and 53 of 59 drafts, with worst absolute and
relative log-probability deltas 0.003114 and 0.004030; the opt-out reproduces
that output. Paired decode in one process on the M5 Max, 160 generated tokens
from a 512-token prompt, three interleaved repetitions with identical tokens:
MTP auto median 46.60 tok/s (43.81-50.52), MTP off 42.04 tok/s
(41.17-47.40), and MTP auto with `VERIFY2_ROWS=0` 17.41 tok/s (17.13-19.24).
Patch `0105` splits an unaligned TensorOps prefill product above 128 tokens
(with `DS4_BONSAI25_MPP_TAILS=1`) into an aligned head on 128-token tiles and a
remainder on 32-token tiles, or on the decode coefficient kernels for
remainders of eight rows or fewer; `DS4_BONSAI25_MPP_TAIL_SPLIT_OFF=1` keeps
the single bounded tile. With every TensorOps route and tails enabled, the
live corpus splits 400 products per run and its output is field for field
identical with and without the split, MTP off and auto: worst deltas
0.003175/0.003992 compensated and 0.002830/0.003889 rounded, zero token
mismatches, 53 of 59 drafts. Paired prefill on the M5 Max, four interleaved
repetitions: 129 tokens 526.3 -> 377.5 ms compensated (+28.3%) and
320.1 -> 249.0 ms rounded (+22.2%); 257 tokens 672.3 -> 590.1 ms (+12.2%) and
408.8 -> 373.1 ms (+8.7%); 513 tokens 1248.6 -> 1136.8 ms (+9.0%) and
740.4 -> 702.0 ms (+5.2%) (on/off medians). The Metal oracle passes the
default, `VERIFY2_ROWS=0` and `=2`; and compensated and rounded TensorOps with
the split on and off, checking reference values, store guards and launch
counters for every remainder branch. For remainders above eight rows the
oracle checks split and unsplit outputs byte for byte (patch `0106`). Patch
`0107` removes the dead bounded TensorOps kernel specialization and the
duplicate pipeline names, and reduces the launch statistics to
`[rounded][n128]`. Patch `0108` clears inherited Metal switches in the route
scripts, replaces the undefined decode harness in the verify2 route script with
the pinned live harness, and adds Makefile targets for the six route scripts;
all six passed on the M5 Max with the pinned PQ2_0 model. Patches `0110` and
`0111` cache the route environment switches, drop the unreachable verify-row
clause from the full-attention gates, report load-time binary16 refusals with
the tensor name, and table the route suffixes.

### Measured decode throughput

Same M6 Mac mini, 16 GiB, `ctx=8192`, 128 generated tokens, fresh processes:

| Variant | Run 1 | Run 2 | Mean |
| --- | ---: | ---: | ---: |
| Coefficient (new default) | 5.8526 | 5.8244 | 5.839 tok/s |
| Scalar (`DS4_BONSAI25_COEFF_OFF=1`) | 2.7018 | 2.7030 | 2.702 tok/s |
| llama.cpp PQ2_0, same host and artifact | — | — | 16.38 tok/s |

The coefficient kernel is about 2.16x the scalar kernel on this host. It does
not reach llama.cpp's 16.38 tok/s, so no claim of parity or superiority is
made. A prefill/decode timing run with `max_tokens=8` still shows the tiled
prefill at about 46.3 tok/s.

### Gates after the change

- `tests/test_bonsai25_metal`: pass, including the pre-existing fault-injection
  cases and the tiled prefill oracle.
- `tests/test_bonsai25_mtp_metal`: all checks pass.
- Pinned live harness: 5/5 prompts pass, zero token mismatches, worst deltas
  0.003122 absolute and 0.004025 relative.
- Satyrn Bonsai live acceptance at `ctx=8192`: 6 passed in 117.54 s.
- `ds4-export.sh` regenerated 33 patches and `ds4-sync.sh` reconstructed an
  identical tree.

These remain informational throughput numbers, not a performance gate.
## RTX 4090 RunPod CUDA fixes and llama.cpp comparison (2026-12-20)

Status: **fixes verified on the RunPod RTX 4090; MTP-on decode is at parity with
PrismML llama.cpp on the same GPU, MTP-off decode remains about 7 % behind, and
prefill is about 38 % ahead.** This section records the CUDA build fix, the four
performance changes landed after main `d3a082a`, and the same-GPU comparison.
It does not claim Metal or broader CUDA coverage.

### Identity and environment

| Field | Value |
| --- | --- |
| Outer base | `d3a082a0f18643678e79640ae6b208a02c906960` (`docs(adr): allow frontier-model consultation (#76)`) |
| Native base | `9b2c4fa1` |
| Native head | `f69644fc` (patches `0070`-`0074`) |
| GPU | NVIDIA GeForce RTX 4090, 24,564 MiB, `sm_89`, RunPod Secure Cloud US-IL-1 |
| Driver | 595.112.13 |
| Compiler | CUDA 12.8.1, GCC 13.3.0, `make CUDA_ARCH=sm_89` (`-O3 -g -lineinfo --use_fast_math`) |
| Host | AMD EPYC 7C13, 21 vCPU, 41 GB RAM; Linux 6.8.0-149-generic; image `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404` |
| Model | `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf`, 6 232 818 944 bytes, SHA-256 `e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431` |
| Generation | context 4096, temperature 0, seed 1, 24 tokens per prompt, 5 recorded prompts |
| Reference | `tests/e2e/bonsai25/reference.json` |

### Changes

- `0070 fix(ds4): close the CUDA Qwen4 decode dispatch block`: restore the
  closing brace lost when the narrow Q4_K/Q6_K matvec dispatch was inserted
  before the end of the BF16-width block in `ds4_qwen4_cuda.cuh`. Without it
  the CUDA build failed at the next template declaration.
- `0071 perf(ds4): cache the CUDA attention tile arch check`:
  `ds4_cuda_attn_tokentile_arch_ok` called `cudaGetDeviceProperties` on every
  short-row attention dispatch. On this host a call measures 1.49 ms and runs
  16 times per generated token; caching the predicate per device raised
  MTP-off decode from ~34.5 tok/s in exploratory runs to 100.80 tok/s in the
  five-prompt benchmark.
- `0072 perf(ds4): drop the PTQ1_0 planar output clear`:
  `ds4_mmq_ptq1_planar_product` zeroed the whole output before the product
  even though the epilogue writes every element. Removing that node removes
  9223 memsets (8.5 ms of kernel time in a 24-token decode window) and updates
  `tests/test_cuda_q8_0_gemv.cu` to expect two kernels and no memset nodes.
- `0073 perf(ds4): skip the CUDA mid-forward Qwen3.5 flush`: keep the
  after-layer-1 `ds4_gpu_flush_commands()` call for Metal only; on CUDA it is
  `cudaDeviceSynchronize` and stalls the single-stream forward. Interleaved
  A/B moved MTP-off decode from 106.20 to 106.55 tok/s.
- `0074 perf(ds4): tune PTQ1_0 decode geometry on Ada`: use one row per item
  for `ncols=1` on `sm_89` (matching `sm_86`) and eight rows per CTA on Ada.
  Interleaved four-pass medians on the final tree: ROWS=4 auto 104.38 tok/s,
  ROWS=1 auto 106.80, ROWS=1 + rows_per_cta=8 107.60.

### Final DS4 benchmark (RTX 4090, `sm_89`)

One warmup plus five fresh measured executions per mode (pass 0 excluded from
medians and ranges). Rates are total prompt tokens / total prefill time and
total generated tokens / total decode time per execution.

| MTP | Prefill tok/s, median (range) | Decode tok/s, median (range) |
| --- | ---: | ---: |
| off | 1265.45 (1248.19-1286.75) | 107.43 (107.10-108.15) |
| on, three drafts, p_min 0 | 1043.00 (1022.17-1074.73) | 206.97 (205.23-207.97) |

Raw measured decode rates are off `107.43, 107.12, 108.15, 107.10, 107.55`
and on `207.97, 206.97, 207.72, 205.87, 205.23` tok/s. Every measured run
passed all five prompts with zero token mismatches, no truncation, worst
absolute log-probability delta `0.056940` and worst relative `0.037369`;
the three-draft runs reported `104` offered drafts, `37` verify calls, `141`
verify rows, `max_rows=4`, `serial_calls=0`.

### Same-GPU PrismML llama.cpp comparison

Official release binary `prism-b12220-41c86f7` (`llama-server` 0.7.0-dev,
build 12220, commit `41c86f7d6`; Linux CUDA 12.8 x64 tarball, `libggml-cuda.so`
contains `sm_89` cubins) was run on the same 4090 with the same PTQ1_0 model
and the recorded PTQ1_0 prism `/completion` payloads from `reference.json`
(5 prompts, 24 tokens, ctx 4096, temp 0, seed 1; 1 warmup + 5 measured passes):

```bash
LD_LIBRARY_PATH=$PWD ./llama-server \
  -m /workspace/models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf \
  --host 127.0.0.1 --port 18101 -ngl 99 -fa on -c 4096 --jinja \
  --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0 -np 1
```

MTP-off used the same command without `--spec-type ...`. The 4090 preset
environment was `GGML_CUDA_GDN_L8P=1 GGML_CUDA_FWHT_MMQ=1
GGML_CUDA_FWHT_MMQ_GLU=1 LLAMA_MTP_PREFILL_LEAN=1 GGML_CUDA_PTQ1_J128=0
GGML_CUDA_ARN_PRE=0`.

| Mode | DS4 median | PrismML default | PrismML preset env |
| --- | ---: | ---: | ---: |
| off decode tok/s | 107.43 | 114.93 (114.81-115.05) | 114.70 (111.60-114.77) |
| off prefill tok/s | 1265.45 | 919.82 (796.23-921.85) | 911.22 (808.70-917.56) |
| on 3 drafts decode tok/s | 206.97 | 212.19 (199.63-219.10) | 200.68 (192.10-212.60) |
| on 3 drafts prefill tok/s | 1043.00 | 665.66 (602.06-694.24) | 786.28 (692.42-862.18) |

### Gates and remaining gap

`tests/test_cuda_q8_0_gemv` passed (planar and fused captures: 2 kernels, 0
memsets), `tests/test_bonsai25_cuda` passed on the 4090, and `ds4-check --model
qwen35` reconstructed the 77-patch series (3 common and 74 qwen35) cleanly.
MTP-off decode remains
about 7 % behind PrismML on the same GPU; traced per-shape accounting attributes
the remaining gap to fixed per-launch cost across the 401 PTQ1_0 product launches
per forward (FFN shapes 850-882 GB/s, attention shapes 700-780 GB/s, output head
936 GB/s, average ~821 GB/s versus the 931 GB/s cold-buffer ceiling). The
structural candidates (sharing FWHT/Q8 transforms across projections, or fusing
parallel projections) were reviewed but not implemented; the 24-token benchmark
also includes the one-time graph capture phase in DS4 and PrismML server-side
timings include their own sampling window. This section makes no Metal claim
and no throughput claim beyond the recorded RTX 4090 corpus.

### Follow-up recheck: MTP auto and prefill tails (2026-12-20)

A fresh RunPod RTX 4090 (pod `5ltzqsk3mq6ctv`, Secure Cloud US-IL-1, CUDA 12.8,
driver 595.112.13, image `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`,
`sm_89`) rebuilt branch `f3ab548` from the patch series and rechecked the CUDA
behaviour corresponding to the Metal MTP/tail work on PR #90 (branch
`feat/bonsai-2-5-27b-metal-speed-v2`). `tests/test_cuda_q8_0_gemv` and
`tests/test_bonsai25_cuda` passed.

CUDA already routes MTP verify rows through the planar multi-row PTQ1_0 kernels
(T=1..8 use `ds4_mmq_ptq1_0_dense_vec` and `ds4_ptq1_pt_switch` cases 1..8), so
no default change was needed. `test_bonsai25_live` passed 5/5 prompts with MTP
off and auto, 0 token mismatches, worst absolute/relative deltas
`0.056940`/`0.037369`, and identical generated token ids. These figures are
single-pass per-prompt medians over the five 24-token decode prompts in one
fresh process per mode, not the warmed-up five-execution corpus benchmark in
the earlier 4090 table. AUTO resolved to three drafts and `p_min 0.1` (the
earlier MTP-on benchmark used explicit three drafts, `p_min 0`). Per-prompt
decode rates were:

| MTP | Decode tok/s median (range) | Counters |
| --- | ---: | --- |
| off | 109.54 (101.39-109.79) | no verify calls |
| auto | 161.51 (139.29-192.00) | 104 offered, 37 verify calls, 141 verify rows, max_rows 4, 0 serial |

CUDA PTQ1_0 prefill uses adaptive MMQ tile selection. Three interleaved
`ds4-bench` runs of the repository README cloned on the pod
(`/workspace/satyrn-agent/README.md`) at 128/129/256/257/512/513 tokens used:

```bash
./ds4-bench --cuda -m /workspace/models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf \
  --prompt-file /workspace/satyrn-agent/README.md \
  --ctx-start N --ctx-max N --ctx-alloc 1024 --prefill-chunk N --gen-tokens 0
```

The single CSV row reports `prefill_tokens = N` and `prefill_tps`; each
reported `prefill_ms` is `N / prefill_tps * 1000`. Median prefill times were
`257.5/269.4/281.6/301.0/365.9/394.4` ms. An experimental 128-token
head/remainder split (dense head, planar tail for remainders up to 8 rows,
dense remainder otherwise) was a temporary uncommitted local edit to
`ds4_bonsai25_cuda.cuh`; its off arm set
`DS4_BONSAI25_CUDA_TAIL_SPLIT_OFF=1` and its on arm left it unset. With the
same three-repetition protocol, median `on - off` deltas were `-2.1` ms at 129
tokens, `+1.0` ms at 257, `-4.7` ms at 513 and `+9.9` ms at 318 (remainder 62).
It gave no consistent gain and was reverted; no CUDA source change is in this
PR. The CUDA MTP and prefill paths already use what the Metal fixes needed
explicitly.
