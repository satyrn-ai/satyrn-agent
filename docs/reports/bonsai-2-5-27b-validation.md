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

The export also refreshed the `From` hash and `[PATCH n/19]` header of the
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
                                                           # pass, 24 patches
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
  each offered `320` drafts, made `114` verify calls over `434` rows with
  `max_rows=4` and `serial_calls=0`.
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

The consumer native live harness passed `5/5` with explicit `3/0`, `320`
drafts offered, `114` verify calls over `434` rows, `max_rows=4`,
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
30-patch series size. The current 78-patch series exports this Metal work as
`0066`-`0069`, with follow-ups in `0070`-`0078`. Packing diagnostic strings
quoted in earlier sections predate `0074`'s rewording.*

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
The current 78-patch series maps `0031`-`0034` to `0075`-`0078`; the older 31
and 33 patch counts below refer to the pre-merge tree. The all-float statement
below is superseded by `0078`'s opt-in fp16 path. That path relaxes the
synthetic Q2_0 tolerance from `2e-4` to `0.12` only when explicitly enabled,
while the default float path keeps `2e-4`; this deviates from the prefill
plan's no-loosening rule and is called out for review. Throughput and live
parity were recorded on the pre-merge 34-patch tree.*

Status: **passing, measured on the M6; Studio comparison blocked on the model.**

The dense Q2_0/PQ2_0 Metal path reached only a batched GEMV: four output rows
and eight token columns per threadgroup, eight scalar FP32 accumulators, no
simdgroup matrix operation. The dense-mm branch in `qwen4_gemv_rows` admits
F32/F16 only and the Q8 branch admits Q8_0, so Q2_0/PQ2_0 fell through the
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
  T = 9/31/32/33 and K = 128/5120/17408 for both packings, plus refusal cases
  for null buffers, zero shapes, short buffers, overflowing offset/shape,
  group-64 PQ2_0 misuse, and `T <= 8`.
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
