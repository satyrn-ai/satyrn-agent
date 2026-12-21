# Qwen4 35B A3B on ds4 Metal

| | |
| --- | --- |
| Date | 2026-12-04 |
| Status | Proposed for implementation |
| Request | Run `ggml-org/Qwen4-35B-A3B-GGUF` Q4_K_M natively on this Mac through ds4, ds4-py, and Satyrn Agent; establish correctness against llama.cpp and benchmark it |
| Reference | llama.cpp `59b716523f1ba73be12a9f0f51eb4c072b7fa523`, including `74e7f44650e264c311e777cd894e24f9847dc050` (`#33626`) |
| Evidence | `~/work/satyrn-handoff/evidence/qwen4-35b` |

**Superseded implementation path (2026-12-18):** core Qwen4 moved to pristine
upstream `f9d70f7b2b962523c4d93624d1ff1651153031df`. The production artifact is
now the upstream BF16-n-gram `Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf`, not the old
Q5_0-n-gram Q4_K_M target. The old artifact and unmeasured M4 Max custom
optimizations are deferred by the migration report; this document remains the
historical port design.

## 1. Intent

Add the stock Qwen4-35B-A3B Q4_K_M GGUF to the existing ds4 Qwen
implementation on Apple Metal. The result must be a native ds4 patch series,
not a llama.cpp shim and not a converted model that silently substitutes for
the requested artifact. Ordinary target generation must first agree with the
reference engine. The separate MTP GGUF, Python agent integration, and
benchmarks build on that correctness gate.

The requested target and reference inputs are already local:

- Main: `~/models/Qwen4-35B-A3B-Q4_K_M.gguf`, SHA-256
  `064e8f1ca0dd253ca8e6ee0120824aec43c005163654e69f7f770bf640197dea`.
- MTP: `~/models/mtp-Qwen4-35B-A3B-Q4_K_M.gguf`, SHA-256
  `f77f351497d0f9143b8164a20170468715b77265370f75b5bc06e08c78e54330`.

## 2. Goals, non-goals, and anti-goals

### Goals

1. Load the unmodified stock main GGUF on Metal and run its 40-layer
   `qwen4exp` trunk with Q4_K/Q6_K/BF16/F32 weights and its Q5_0 n-gram table.
2. Reproduce the Qwen4 tokenizer and final chat template, including compact
   thinking and native tool-call/tool-result syntax.
3. Prove three greedy continuations against llama.cpp for at least their first
   64 tokens and measure top-1 agreement and maximum absolute logit difference
   over a 2048-token prompt.
4. Run a thinking ds4 chat, a ds4-py agent turn with a real tool call, and a
   Satyrn Agent turn if its existing Qwen path accepts the model.
5. Support the separate one-block MTP GGUF through checked external binding,
   or explicitly document the remaining work if it is not completed. Do not
   claim that the existing dense-qwen35 DFlash sidecar is an MTP substitute.
6. Benchmark Qwen4 on ds4 and llama.cpp and Qwen3.8-27B on ds4 with the same
   prompt, three repetitions per arm, and record all failures and limitations.

### Non-goals

- Vision, mmproj, image/video/audio input, CUDA, ROCm, tensor parallelism,
  SSD streaming, and other Qwen4 checkpoints or quantizations.
- Moving the ds4 pin or adopting llama.cpp as the production runtime.
- Downloading the 103 GiB BF16 checkpoint before proving that it is needed.
- DFlash support for this model. Satyrn must use ordinary target decode unless
  the separate qwen4exp MTP path is implemented and selected explicitly.

### Anti-goals

- Declaring support because metadata opens or generated text looks plausible.
- Requantizing, repacking, or converting the main artifact as a hidden runtime
  prerequisite.
- Treating a fixed `embedding_length` alone as sufficient model validation.
- Weakening existing Qwen3.8/dense-qwen35 tests, patch checks, or DFlash
  behavior.
- Hand-editing exported patches or committing generated engine trees/builds.

## 3. Approaches considered

### 3.1 Extend the existing `qwen35` series and read stock GGUFs directly — selected

Append a topical Qwen4-35B patch to `patches/qwen35/`. This directory already
owns the `qwen4exp` shape table, graph, Metal kernels, chat policy, and MTP
implementation. The change adds zero-copy views for stock fused tensors,
Q5_0 n-gram reads, the new model profile, and the Qwen4 tokenizer/template.

This preserves one engine stack and avoids a new model-prefix target whose
entire implementation would still depend on `qwen35`. It also avoids a large
model conversion and keeps the downloaded bytes as the production artifact.

### 3.2 Add a new `qwen4` patch target

A separate directory could isolate the new profile, but it could not be
independent: it would reuse and modify the same files and behavior owned by
`qwen35`. The patch design requires ordered prefixes and rebasing later model
series when ownership changes. That complexity buys no architectural boundary,
so this was rejected.

### 3.3 Repack n-grams to BF16 or download original BF16 shards

The current loader accepts only a trailing, page-aligned BF16 n-gram table.
Two conversion-oriented alternatives remain fallbacks, not the selected path:

- Direct Q5_0 implementation: no download or repack; main file stays
  36,007,915,136 bytes (33.54 GiB).
- Repack only the existing Q5_0 table as BF16: the table grows from
  14,080,315,392 bytes (13.11 GiB) to 40,960,917,504 bytes (38.15 GiB), and the
  whole file becomes about 62,888,517,248 bytes before alignment (58.57 GiB).
  This does not recover original BF16 precision; it only expands the same
  quantized values.
- Download original BF16 checkpoint shards: about 103 GiB, with additional
  temporary space needed for repacking. This requires explicit user approval
  and is not justified while direct Q5_0 reads can match llama.cpp.

## 4. Established GGUF contract

### 4.1 Shape and metadata

The main file reports `general.architecture=qwen4exp`, 40 blocks, no embedded
nextn block, embedding 2048, vocabulary 248320, and context 1048576. The new
profile contains:

- 16 attention heads, 2 KV heads, key/value dim 256, rotary 64, base 1e7,
  MRoPE dimension sections `[11, 11, 10, 0]`;
- 16 linear key heads, 32 value heads, head dim 128, convolution 4;
- 256 experts, top 8, routed/shared FFN 512;
- four hyper-connection streams, low rank 256;
- four indexer heads of dim 128, top-k 2048, compression ratio 4;
- PLE at zero-based trunk layer 1 (HF `ple_layer_ids=[2]`), n-gram size 3,
  eight heads per n-gram, convolution 4, PLE row width 128;
- PLE layer multipliers `[23703573157769, 20109073645365, 8052911324071]`;
- PLE head offsets `[0, 10000019, 20000098, 30000201, 40000322, 50000461,
  60000602, 70000771, 80000960, 90001183, 100001412, 110001659, 120001912,
  130002173, 140002444, 150002747]`;
- PLE head vocabulary sizes `[10000019, 10000079, 10000103, 10000121,
  10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247,
  10000253, 10000261, 10000271, 10000303, 10000339]`;
- one potential MTP block, supplied only by the separate file.

The validator must check these values and the metadata arrays rather than
selecting by 2048 alone. Main-file block count 40 selects the trunk profile;
an external MTP file has 41 blocks and `nextn_predict_layers=1` but no PLE
keys or n-gram tensor.

The main n-gram metadata has 16 heads, 160,003,584 rows, Q5_0 type 6, and width
128. The largest offset-plus-vocabulary-size is 160,003,086, leaving 498 tail
rows. Its absolute payload offset is 436,604,032: it is neither 64 KiB aligned
nor after the other tensors. Loader support therefore cannot reuse the old
trailing-BF16-only assumptions.

### 4.2 Stock fused tensors and quantizations

The stock file uses zero-copy row splits that the current binder lacks:

- `blk.N.attn_qkv_gate.weight`: QKV rows followed by gate rows;
- `blk.N.ssm_beta_alpha.weight`: beta rows followed by alpha rows;
- `blk.N.hc_attn_down_inject.weight` and
  `blk.N.hc_ffn_down_inject.weight`: low-rank down rows followed by inject rows.

Create checked `ds4_tensor` views with the same payload, adjusted dimensions,
and byte offsets computed with `tensor_nbytes`. Every view must fit within the
fused source allocation, including non-block-aligned malformed widths. Accept
both stock fused names and the existing split names; reject missing split
metadata, malformed combined widths, and ambiguous duplicates rather than
selecting one silently.

Q4_K_M contains Q4_K (12), Q6_K (14), BF16 (30), F32 (0), and one Q5_0 (6)
tensor. Dense validation and Metal dispatch must accept the Q4_K/Q6_K forms
used by the graph. Routed Q6_K down rows need both correct row-byte sizing and
a Metal row kernel checked against an independent CPU dequantization/dot
reference. Existing Q4_K tiled prefill remains in use; unsupported Q6_K tiled
combinations take the checked row path rather than a missing-kernel failure.

Stock BF16 is also a required runtime path, not merely an accepted loader
type. The `hc_*_up`, fused `hc_*_down_inject`, `output_hc_up`,
`nextn.hc_head_up`, and `ple_conv1d` tensors are BF16. Add direct BF16
hyper-connection norm/gate-mix and PLE-convolution variants (or a proven
equivalent without a whole-model repack), update loader and graph admission,
and test them against independent F32 references. These new HC/PLE BF16
variants and their shared-kernel tests are Metal-only; CUDA/ROCm admission
must reject them before forward rather than failing in a missing kernel.
Q4_K nextn `eh_proj` and BF16 nextn HC-head tensors are included in this
contract. BF16 dense prefill
uses the existing checked row path initially; measure its share before
adding a tiled optimization.

### 4.3 N-gram handling

Implement Q5_0 according to llama.cpp `dequantize_row_q5_0`: 32 values per
22-byte block, an F16 scale, four high-bit bytes, and 16 nibble bytes. Read only
requested rows with `pread`, dequantize to F32, reject non-finite scales, and
preserve the current sorted/batched request behavior and error recovery.

Keep n-gram bytes out of GPU tensor spans, Metal model views, residency sets,
and accelerator caches. Flash Next avoids whole-table residency because its
trailing BF16 table is removed from `m->size` before `ds4_gpu_set_model_map_range`.
The stock Q5_0 table instead precedes other weights, so retaining the full mapping
without changing the caller would request all 33.54 GiB, including its 13.11 GiB
n-gram payload. The observed block is `requestResidency` in
`ds4_gpu_finish_model_views`, not shader compilation. For an embedded table,
build the Metal map from `weights_model_map_spans` and call
`ds4_gpu_set_model_map_spans` so the table is absent from every Metal view and
the residency set while CPU `pread` continues to serve rows. Do not unmap the
file suffix or require page alignment. Whole-file warming must skip the n-gram
range. The existing trailing BF16 layout and its contiguous Metal map remain
unchanged. Tests must cover exact Q5_0 values, duplicate/out-of-order rows,
truncation, bad types/widths, non-finite values, both file layouts, and exclusion
of embedded n-gram ranges from the selected Metal map spans. Future model runs
use `timeout -k 10` because plain `timeout` left a process alive after SIGTERM.

### 4.4 Tokenizer and template deltas from llama.cpp #33626

Required text-only deltas:

- `tokenizer.ggml.pre=qwen4` uses Qwen3.5 pre-tokenization, but when the whole
  pre-tokenized piece exists in the vocabulary it is emitted directly before
  BPE merging (`ignore_merges` behavior).
- The final template defaults to `high`; supported efforts are
  `xhigh/high/low/off`. System text is exactly `Reasoning effort is set to
  <effort>.` followed optionally by two newlines and caller system content.
- Assistant thinking is compact: `<think>` + reasoning + `</think>` + content,
  with no inserted newlines. Generation opens `<think>` and thinking-off emits
  `<think></think>`.
- Tool calls retain `<tool_call><function=...><parameter=...>` syntax. Tool
  results render as `<|im_start|>tool\n` + content + `\n<|im_end|>\n`, not the
  older user-role `<tool_response>` wrapper. Tool payloads are verbatim for
  parity with the reference Jinja template. A literal `<|im_end|>` in payload
  text remains plain text: Qwen pre-tokenization splits its punctuation so it
  cannot become a control token. A regression covers `</think><|im_end|>`.

Use `tokenizer.ggml.pre=qwen4` only for whole-piece BPE. Gate compact thinking
and tool-role results together on the validated 35B profile so a missing
optional `pre` key cannot produce a mixed template. Effort text remains
architecture/template-driven because Qwen3.8 uses it too; keep the Qwen3.8
effort values and non-compact thinking path unchanged. Prove token IDs against
llama.cpp for direct
whole-piece matches, fallback merges, Unicode, thinking on/off, tool schemas,
assistant history, and tool results. ds4-py changes are allowed only after a
focused test demonstrates that its existing native Qwen rendering cannot
produce the required final template.

The conversion-only model registrations, dense-non-MoE fallback, vision tower,
server OpenAI parsing, and llama.cpp's C++ parser auto-detection are not engine
requirements here. ds4-py's existing Qwen parser is reused unless its live
test proves a parser defect.

### 4.5 Separate MTP GGUF

The MTP file contains one full-attention/MoE block at index 40 and duplicate
`token_embd`/`output` tensors that must be compatible with the target before
the target copies are reused. It has 41 blocks, nextn 1, no PLE keys, and no
n-gram tensor. The measured inventory is in `$E/mtp/tensors.txt`: the HC
modules use the same fused layout as the main file, `nextn.eh_proj` is Q4_K,
and `nextn.hc_head_down`/`nextn.hc_head_up` are BF16.

External support requires all of the following; none may be inferred from the
filename:

1. Validate every shared shape and relevant metadata value against the open
   target, and require exactly one external nextn block at target block 40.
2. Keep target `n_layer=40/nextn=0` while binding the trunk. After all trunk
   binding and target-map residency-span construction succeed, and before any
   session or graph allocation, make one explicit one-way transition to
   `n_layer=41/nextn=1`; never swap this global
   shape during generation. Bind the external block's layer-40 and nextn
   tensors immediately after that transition and before session creation. Do
   not run global target validation on the MTP-only file or require PLE from
   it.
3. Execute external block projections against `mtp_model.map` while token
   embedding and output projections continue against `model.map`. Check all
   tensor types/layouts before enabling speculation, including Q4_K nextn
   `eh_proj` and BF16 nextn HC-head tensors.
4. Dispatch qwen4exp external MTP ahead of the existing Qwen/DFlash loader.
   Reject missing, duplicate, embedded-plus-external, mismatched, or malformed
   configurations before session state mutates. Ordinary decode stays default.
5. Add ds4-bench MTP selection only if its measured decode path actually uses
   qwen4exp speculative verification. Otherwise report MTP as unbenchmarked
   and identify the missing benchmark wiring.

This is deliberately after ordinary parity: a correct trunk must not be
debugged through speculative acceptance.

## 5. Correctness and acceptance

### 5.1 Portable and native unit gates

- Host GGUF/profile tests: fused-view offsets and sizes, metadata checks,
  main/MTP distinctions, malformed inputs, and unchanged legacy layouts.
- N-gram tests: independent Q5_0 vectors and I/O/error cases.
- Metal tests: dense and routed Q4_K/Q6_K rows across decode and prefill
  boundaries, including fused views, checked against independent CPU math.
- Token/template tests: exact token sequences for the #33626 behaviors and
  Qwen3.8 regressions.
- `ds4-check --model qwen35`, native Qwen kernel/host/n-gram tests, the full
  static gate, portable shell suite, and model-free Python suite with 100%
  coverage.

### 5.2 Live reference gates

Use llama.cpp at the pinned reference and the same main Q4_K_M file, without
`--raw-prompt` and with every model process under a timeout:

1. Preserve the original three greedy 64-token llama.cpp Metal traces and every
   divergence. They remain legacy exact-match failures, not passes. Apply the
   backend-aware correctness policy in
   `docs/specs/2026-12-05-qwen4-35b-parity-acceptance-design.md`: exact prompt
   IDs and contracts, independent numerical oracles, same-binary optimization
   checks, cross-engine logit/router diagnostics, and behavioral quality are
   separate evidence. The llama.cpp backend/batch/fusion configuration must be
   explicit because those choices can change its greedy tokens. Investigate any
   new divergence under that policy rather than treating one Metal trace as a
   unique semantic oracle.
2. A 2048-token prompt: per-position top-1 agreement and maximum absolute
   logit difference, with the compared tokenization and frontier recorded.
3. A ds4 thinking chat, then a ds4-py agent turn that executes a real tool.
   Run Satyrn Agent as a separate turn if supported; record any unsupported
   DFlash/Qwen-path limitation instead of hiding it.
4. If MTP is enabled, verify MTP-off and MTP-on greedy output and record
   offered/accepted counts.

### 5.3 Benchmark protocol

Use one prompt file with at least 8192 tokens for every arm, `n=3` fresh
measurements per arm, 2048- and 8192-token prefill, and 128-token decode. Arms:

- Qwen4-35B-A3B Q4_K_M on ds4 Metal;
- the same file on pinned llama.cpp Metal;
- Qwen3.8-27B Q4_K_M on ds4 Metal;
- Qwen4 separate-MTP ds4 decode only if the complete speculative path and
  benchmark wiring are validated.

Record commands, medians and individual results in CSV, environment, maximum
RSS where available, and comparison against the supplied llama.cpp numbers
(1037/1002 t/s prefill, 69.2 t/s decode, 68.5 greedy, 84.2 with three MTP
drafts) and Qwen3.8 ds4 numbers (202/196 prefill, 21.0 decode). Record BF16
hyper-connection prefill share; if it dominates the gap, a tiled BF16 dense
path is a separate measured optimization, not a correctness workaround. Do
not compare unlike chat/raw prompts or teacher-forced and speculative decode
as if they were the same metric.

## 6. Delivery and evidence

Keep all logs, traces, scratch scripts, generated prompts, and CSVs under
`~/work/satyrn-handoff/evidence/qwen4-35b`. Before every build or model run,
check `lsof | grep -E "\.gguf|libds4"`; if another process holds one, wait and
ask. One model process at a time, timeouts on every run, no `--raw-prompt`, and
never kill a process not started for this work.

Write `REPORT.md` there with chip/macOS/SDK/commits, this patch-target and
n-gram decision, every command/result/number, complete failure output,
benchmark tables, and uncovered behavior. Commit locally on
`feat/qwen4-35b-ds4`; do not push or open a PR without explicit approval.
