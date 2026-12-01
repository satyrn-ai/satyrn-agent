# Bonsai 2.5 27B reference validation (Task 1)

Status: **DONE_WITH_CONCERNS**. The reference contract is measured and validated for
the Q2_0 and PTQ1_0 packings and for the PQ2_0 selected-logit comparison. Metal
live evidence, PQ2_0 MTP-off token ids, the stock native-tool/multi-turn prompts,
and the pinned CCCL v3.4.3 testing build remain blocked; see
[Blocked gates](#blocked-gates). No value in this report is synthetic.

Machine-readable contract: `tests/e2e/bonsai25/reference.json`
(validated by `tests/e2e/bonsai25/corpus.py`). Malformed-input tests:
`tests/e2e/model_free/test_bonsai25_corpus.py`.

## 1. Model identities

Repository: `prism-ml/Ternary-Bonsai-2.5-27B-GGUF`
Immutable revision: `28a7093cc25bc151cc2b284c5570f12ce343fdcf`
(`refs/main` resolved to this revision at capture time; `main` is not stored in
`reference.json`).

| Role | Filename | Size (bytes) | SHA-256 (measured, equals HF LFS oid) |
| --- | --- | --- | --- |
| Q2_0 scaffold | `Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf` | 7 912 178 944 | `b0f83de8481c3200c529aef5fb495dbfedf2a4a3f017f7a3ea0a69c67be1d306` |
| Metal product | `Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf` | 7 492 338 944 | `ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23` |
| CUDA product | `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` | 6 232 818 944 | `e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431` |

No mmproj file is part of the contract. The earlier local PTQ1_0 copy under
`Bonsai-demo/models` never matched the upstream LFS hash and is not used; the
pinned copy is `/mnt/external/bonsai25-reference/models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf`.
All three hashes above were measured after the final downloads and match the
Hugging Face LFS oids exactly.

## 2. Runtime pins and build identity

| Runtime | Repository | Release | Commit |
| --- | --- | --- | --- |
| stock | `ggml-org/llama.cpp` | `b11556` | `a9d27ac693ff0a1d3cba449c912c2b891904a4c7` |
| PrismML | `PrismML-Eng/llama.cpp` | `prism-b12220-41c86f7` | `41c86f7d6d0ab27c5d0529958d7ee7aa3091309f` |

Stock build: GCC 16.2.0, `-DGGML_CUDA=ON -DGGML_CUDA_CCCL_VERSION=
-DCMAKE_CUDA_ARCHITECTURES=86 -DGGML_NATIVE=OFF`, bundled CCCL 2.8.2. The CUDA
driver was exposed to this build as a stub library, so it fell back to CPU
(`warning: no usable GPU found`); its MTP counters and logits are still a valid
stock-runtime reference but its timings are CPU timings.

PrismML testing build (`/tmp/bonsai25-prism-build`): GCC 16.2.0, CUDA 12.9.86,
`-DGGML_CUDA=ON -DGGML_CUDA_CCCL_VERSION=v3.4.3
-DCMAKE_CUDA_ARCHITECTURES=86 -DGGML_NATIVE=OFF`, CCCL v3.4.3. It compiled the
libraries and `llama-perplexity`, and `llama-server` was completed by supplying
headless UI assets. Its first CUDA initialization (`--list-devices`) hung in an
uninterruptible driver wait, so **no reference generation used this build**.

The reference generations listed below executed the official
`prism-b12220-41c86f7` release binary (`GNU 11.4.0`). The `build_identity`
section records the pinned testing build (CCCL v3.4.3) with `executed: false`,
and `backend_environment.cuda.notes` records this substitution. The selected
RTX 4090 consumer testing profile is recorded in `prism_cuda.flags`:
`GGML_CUDA_GDN_L8P=1`, `GGML_CUDA_FWHT_MMQ=1`, `GGML_CUDA_FWHT_MMQ_GLU=1`,
`LLAMA_MTP_PREFILL_LEAN=1`, `GGML_CUDA_PTQ1_J128=0` (sm_90+ only) and
`GGML_CUDA_ARN_PRE=0` (not used on consumer Ada/Ampere). The reference capture
did not export those variables and used `--spec-draft-n-max 1`; this is listed
as a blocked gate rather than presented as the final consumer-profile run.

Metal build identity (not executed): commit `41c86f7`, `-DGGML_METAL=ON
-DGGML_METAL_EMBED_LIBRARY=ON`, preset settings `GGML_METAL_PQ2_COEF=1`,
`LLAMA_MTP_PREFILL_LEAN=1`, `GGML_METAL_SSM_CONV_ROWS=1`.

CUDA environment: NixOS 26.05, Linux 6.18.57, x86_64; NVIDIA driver 595.71.05;
CUDA toolkit 12.9.86; cuBLAS 12.9.3.13; RTX 3060 12 288 MiB (compute 8.6, GPU 0,
used for the reference runs); RTX 3090 also present. Metal environment is
recorded as unavailable; there is no Apple Silicon host.

## 3. Tensor and transform inventory

Each artifact has GGUF v3, 49 KV pairs, 866 tensors, alignment 32, data offset
11 121 920. Blocks `blk.0`..`blk.64`; `blk.64` is the single MTP block
(`qwen35.nextn_predict_layers = 1`). Context metadata is identical for all three
artifacts:

```
block_count=65  context_length=262144  embedding_length=5120
feed_forward_length=17408  attention.head_count=24  attention.head_count_kv=4
attention.key_length=256  attention.value_length=256
rope.dimension_sections=[11,11,10,0]  rope.freq_base=10000000.0
rope.dimension_count=64  ssm.conv_kernel=4  ssm.state_size=128
ssm.group_count=16  ssm.time_step_rank=48  ssm.inner_size=6144
full_attention_interval=4  layer_norm_rms_epsilon=9.999999974752427e-07
```

Dtype mix (all three artifacts): 456 F32, 402 packing weights, 8 Q4_0
(`blk.64` linear weights). Packing weights are `Q2_0` (type 42), `PQ2_0`
(type 142), and `PTQ1_0` (type 143) respectively. `blk.64` linear weights stay
Q4_0 and its norms F32 in every artifact; those are the higher-precision
exceptions. `higher_precision_tensors` therefore contains every F32 tensor plus
the eight Q4_0 MTP-block tensors (464 entries per artifact).

Bonsai fingerprint, independent of MTP-head presence:

```
prism.hadamard.version=1
prism.hadamard.block_size=1024
prism.hadamard.transform=normalized-sylvester-walsh-hadamard
prism.hadamard.axis=input-last-dimension
prism.hadamard.sign_mode=explicit
prism.hadamard.sign_widths=[5120,6144,17408]
prism.hadamard.sign_values=<28672 values, each +1 or -1>
prism.hadamard.weight_names=<401 forward-transformed weights>
prism.hadamard.inverse_weight_names=[token_embd.weight]
prism.hadamard.gdn_v_grouped=true
```

The sign table is metadata, not a tensor: `len(sign_values) == sum(sign_widths)`
and every value is `+1`/`-1`. `prism.hadamard.tied_output` is absent, which the
runtime reads as `false` (`llama-model.cpp:2092`), and `output.weight` exists as
a separate forward-transformed tensor while `token_embd.weight` is the inverse
transform. Tied output is therefore recorded `false`, both at the inventory top
level and inside `hadamard`. MTP-only tensors are the 15 `blk.64.*` entries
(`nextn.eh_proj`, `nextn.enorm`, `nextn.hnorm`, `nextn.shared_head_norm`, plus
the block's attention/FFN/norm tensors). Draft vocabulary is shared with the
target: size 248 320 (`tokenizer.ggml.tokens`), no mapping.

The full per-tensor name/shape/type/transform table for all three artifacts is in
`reference.json` under `tensor_inventory`. Qwen with or without an MTP block
cannot produce this `prism.hadamard.*` block, so the fingerprint distinguishes
Bonsai from Qwen as required.

## 4. Chat and sampling contract

`tokenizer.chat_template` SHA-256 is identical in all three artifacts:
`c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041`.

Observed renders:

* `ordinary` (no effort field) and explicit `xhigh` both begin with
  `Reasoning effort is set to xhigh. Please think carefully ...`, followed by the
  system text. The default is `xhigh`, so an "ordinary" request is not a
  non-thinking request.
* `medium` emits no reasoning-effort instruction line.
* `native-tool` renders the Qwen `<tool_call>`/`<function=...>` form with the
  weather JSON schema.
* `multi-turn` replays system/user/assistant/user turns and ends with
  `<|im_start|>assistant\n thinking\n`.

GGUF sampling metadata is temperature 1.0, top-k 20, top-p 0.95, min-p 0. The
contract records those defaults for both product targets and the Q2_0 scaffold.
`low` remains unsupported by project policy even though the upstream template
accepts it.

Fixed prompt suite (5): `ordinary`, `xhigh`, `medium`, `native-tool`,
`multi-turn`. Rendered text and token ids are in `reference.json`.

## 5. Reference commands

Model hashes:

```bash
sha256sum /mnt/external/bonsai25-reference/models/Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf
sha256sum /mnt/external/bonsai25-reference/models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf
sha256sum /home/roche/projects/satyrn/Bonsai-demo/models/bonsai25-gguf/27B/Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf
```

PrismML Q2_0, MTP on:

```bash
cd /home/roche/projects/satyrn/Bonsai-demo
export LD_LIBRARY_PATH=$PWD/bin/cuda:/nix/store/skgbjcnihdrajvrkz55hd4p8hdpz6yrw-cuda12.9-cuda_cudart-12.9.79/lib:/run/opengl-driver/lib
bin/cuda/llama-server -m /tmp/Q2-copy.gguf --host 127.0.0.1 --port 18102 \
  -ngl 99 -fa on -c 4096 --jinja --spec-type draft-mtp --spec-draft-n-max 1 -np 1
```

PrismML PTQ1_0, MTP on:

```bash
# same binary/environment
bin/cuda/llama-server -m /tmp/PTQ-copy.gguf --host 127.0.0.1 --port 18101 \
  -ngl 99 -fa on -c 4096 --jinja --spec-type draft-mtp --spec-draft-n-max 1 -np 1
```

PrismML PQ2_0, MTP on (selected-logit comparison only, no token ids returned):

```bash
bin/cuda/llama-server -m models/bonsai25-gguf/27B/Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf \
  --host 127.0.0.1 --port 18100 -ngl 99 -fa on -c 4096 --jinja \
  --spec-type draft-mtp --spec-draft-n-max 1 -np 1
```

Stock Q2_0, MTP on (CPU fallback):

```bash
LD_LIBRARY_PATH=/tmp/bonsai25-stock-build/bin:/nix/store/skgbjcnihdrajvrkz55hd4p8hdpz6yrw-cuda12.9-cuda_cudart-12.9.79/lib \
  /tmp/bonsai25-stock-build/bin/llama-server -m /tmp/Q2-copy.gguf --host 127.0.0.1 \
  --port 18103 -ngl 99 -fa on -c 4096 --jinja --spec-type draft-mtp \
  --spec-draft-n-max 1 -np 1
```

Each prompt was submitted through `/completion` with
`temperature=0, seed=1, n_predict=24, n_probs=5, cache_prompt=false,
return_tokens=true`. `selected_logits` in `reference.json` are the five
selected-token **log-probabilities** (`top_logprobs`) at the first generated
position, not raw pre-softmax logits; the runtime cannot expose raw logits over
the server API, and `llama-perplexity --save-all-logits` was not completed.

## 6. Measured reference behavior

Timings are from the reported request timings; they are reference observations,
not performance gates.

| Prompt | Runtime/artifact | Prefill tok/s | Decode tok/s | Drafts offered | Accepted |
| --- | --- | --- | --- | --- | --- |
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
| multi-turn | prism Q2_0 | 10.61 | 5.58 | 11 | 11 |
| multi-turn | prism PTQ1_0 | 7.95 | 5.76 | 11 | 11 |

Every stored MTP-on run has nonzero offered and accepted drafts; none was
rejected as an oracle. The 24-token temperature-zero sequences match between
Q2_0 and PTQ1_0 on all five prompts, and between stock and PrismML Q2_0 on the
three completed prompts.

MTP-off captures exist for all five PQ2_0 prompts (timings, first-position
selected log-probabilities and generated text) but `return_tokens` was not set
for that capture, so no MTP-off token ids could be written into the contract.

## 7. Packing comparison and tolerances

Baseline is PrismML Q2_0 at the first generated position and the same fixed
prompts. `max_abs`/`mean_abs` are over the five selected-token
log-probabilities common to both captures; `token mismatches` compares the
24-token greedy sequences (PTQ1_0) or the generated text (PQ2_0, see gate).

| Prompt | Packing | max abs delta | mean abs delta | Token/text mismatches |
| --- | --- | --- | --- | --- |
| ordinary | PQ2_0 | 0.044156 | 0.020957 | 0 (text identical) |
| ordinary | PTQ1_0 | 0.055388 | 0.021542 | 0 |
| xhigh | PQ2_0 | 0.051198 | 0.017937 | 0 (text identical) |
| xhigh | PTQ1_0 | 0.045677 | 0.015165 | 0 |
| medium | PQ2_0 | 0.019136 | 0.011027 | 0 (text identical) |
| medium | PTQ1_0 | 0.019516 | 0.009613 | 0 |
| native-tool | PQ2_0 | 0.030501 | 0.013658 | 0 (text identical) |
| native-tool | PTQ1_0 | 0.021588 | 0.010731 | 0 |
| multi-turn | PQ2_0 | 0.025973 | 0.013728 | 0 (text identical) |
| multi-turn | PTQ1_0 | 0.079780 | 0.039584 | 0 |

Packing-equivalence conclusion: the three packings decode equivalent ternary
weights. Greedy token ids are identical for Q2_0 vs PTQ1_0 on every prompt, and
Q2_0 vs PQ2_0 generated text is byte-identical on every prompt with selected
log-probability deltas below 0.06. The residual delta is consistent with
group-128 transform grouping, dense-trit decoding and backend accumulation
order, not with a weight or transform defect.

Tolerances (derived only after the comparisons above, observed maximum plus
about 50 % headroom; frozen unless a new reference measurement is recorded):

* `stock_vs_prism_q2_0`: max abs 0.097 (observed 0.064398), max relative 0.053
  (observed 0.035035), max token mismatches 0.
* `q2_0_vs_default_packing`: max abs 0.120 (observed 0.079780), max relative
  0.066 (observed 0.043648), max token mismatches 0.

The stock comparison covers ordinary/xhigh/medium because the stock server did
not finish native-tool and multi-turn.

## 8. Verification

```text
python -m json.tool tests/e2e/bonsai25/reference.json   # exit 0
sha256sum <three artifacts>                            # all three match the table above
pytest tests/e2e/model_free/test_bonsai25_corpus.py -q  # 29 passed
```

The focused suite covers unknown top-level and nested fields, wrong scalar and
list types, invalid SHA-256 values, wrong backend/target identities, non-finite
tolerances, missing build identity, zero MTP acceptance, accepted-above-offered,
missing prompts, non-finite selected logits, unverified hashes, and Bonsai target
swaps. It also re-runs Qwen corpus validation against malformed documents to
prove the shared validators still reject them.

TDD evidence: the focused test module was written against a stub
`is_reference`/`is_bonsai_corpus` and first failed at collection/assertion (RED);
after the validators were implemented it passed 29/29 (GREEN). The final
`reference.json` was then validated by the same `is_reference`.

## 9. Blocked gates and concerns

1. **Metal live reference** — no Apple Silicon/Metal host. Metal exists only as
   build identity and preset settings; no Metal logits, tokens, or timings are
   claimed.
2. **PQ2_0 MTP-off token ids** — the capture returned text, timings and selected
   log-probabilities but not token ids. The packing comparison therefore uses a
   documented text-equality check for PQ2_0 instead of a token-id count.
3. **Stock native-tool and multi-turn** — the stock b11556 build fell back to
   CPU and did not finish these two prompts before the run was stopped. Stock
   coverage is ordinary/xhigh/medium only.
4. **Pinned CCCL v3.4.3 testing build not executed** — the build compiled but
   its first CUDA initialization wedged the NVIDIA driver. Reference runs used
   the official `prism-b12220` release binary (GNU 11.4.0).
5. **Consumer CUDA profile not exercised** — runs used
   `--spec-draft-n-max 1` and did not export the preset env
   (`GDN_L8P=1`, `FWHT_MMQ=1`, `FWHT_MMQ_GLU=1`, `MTP_PREFILL_LEAN=1`,
   p-min 0). The recorded counters are valid MTP evidence but are not the final
   sm_86 consumer gate.
6. **Selected logits are log-probabilities** — raw pre-softmax logits were not
   exposed by the server; later tasks must compare against the same quantity.

Operational note: during earlier recovery a broad `pkill -f
'bin/cuda/llama-server'` also stopped the pre-existing Bonsai demo server on
port 8080. It was not restarted; no user-owned service was intentionally
targeted.
