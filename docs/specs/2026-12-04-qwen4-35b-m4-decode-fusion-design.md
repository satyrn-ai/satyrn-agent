# Qwen4-35B M4 BF16 Decode Combine-Norm Design

Date: 2026-12-04
Branch: `feat/qwen4-35b-ds4`

## Intent

Reduce ordinary Qwen4-35B decode time on M4 Max with one narrowly scoped
kernel change: BF16 hyper-connection combine-normalization. Do not change the
stock GGUF, quantization, prefill dispatch, Q6_K linear projections, external
MTP, or CUDA/NAX paths.

Current decode is about 46.17 t/s versus llama.cpp's measured 67.2 t/s. Host
encode is about 0.35 ms and GPU execution about 20.30 ms, so this is a GPU
kernel/memory problem, not a host-configuration problem. This change alone is
not expected to close the full gap.

## Why the scope changed

An earlier proposal also paired Q6_K linear QKV+gate through multi-GEMV.
Review showed that multi-GEMV is the fallback path, while current Q6_K decode
uses the tuned matvec. Removing a few dispatches would save far less than
0.35 ms and could be slower. That pair is dropped, not deferred implicitly.

## Current constraint

`kernel_qwen4_hc_combine_norm` already abstracts injection reads through
`qwen4_w_*`, but only F16 is instantiated. Stock HC inject tensors are BF16.
The host wrapper rejects type 30, and the graph gate is restricted to F16.
A separate predicate is needed so enabling this fusion does not also enable
the unrelated Q8 pair on M4 Max.

## Goals

- Add a BF16 `kernel_qwen4_hc_combine_norm` instantiation using
  `qwen4_w_bf16`.
- Accept type 30 in the host wrapper and select the BF16 pipeline.
- Make BF16 fusion opt-in on M4 Max with a dedicated
  `ds4_gpu_qwen4_hc_combine_norm_enabled()` predicate, leaving the Q8 pair's
  existing device predicate unchanged. Metal defaults to disabled, while the
  historical F16 default on M3 Ultra and CUDA remains enabled. Every new BF16
  path is opt-in.
- Preserve exact F16 results, separate output/injection buffers, and both
  alias rejections.
- Measure numerical equality and decode throughput before/after.

## Non-goals

- Q6_K QKV+gate fusion, LM-head redesign, GDN/QSA work, external MTP,
  CUDA/ROCm, NAX, or multi-GPU changes.
- A guarantee of llama.cpp decode parity or superiority.
- Any change to prefill (`n_tok > 64`) or external-MTP draft behavior.

## Approaches considered

1. **BF16 combine-norm only (selected).** It uses an existing templated kernel
   and addresses a real stock-type gap without replacing tuned Q6_K kernels.
2. Q6_K pair via multi-GEMV. Rejected because it uses the slower fallback
   kernel while saving negligible host time.
3. LM-head or external-MTP work. Separate, larger designs.

## Design

### BF16 combine-normalization

Add `QWEN4_HC_COMBINE_NORM_INSTANCE(bf16, qwen4_w_bf16)` and register its
pipeline. Extend `ds4_gpu_qwen4_hc_combine_norm_tensor` to accept type 30 and
select the BF16 pipeline while retaining F16 behavior.

The fused path remains limited to `T == 1`, no active MTP predictor, four HC
streams, and F16 or BF16 inject weights. Other types and prefill keep the
existing two-call HC path. CUDA's existing F16 wrapper stays intact: its
`ds4_gpu_qwen4_hc_combine_norm_enabled()` delegates to the existing decode
fusion predicate, while the ROCm stub returns 0. CUDA therefore preserves its
previous F16 dispatch and does not enter the new BF16 path.

### Dedicated enable predicate

Add `ds4_gpu_qwen4_hc_combine_norm_enabled()` and declare it in `ds4_gpu.h`.
The `DS4_QWEN4_HC_COMBINE_NORM` environment variable provides explicit A/B
control. A/B on M4 Max produced exact logits but a small median decode
regression, so the final default remains disabled on Metal and the BF16 path
is opt-in on M4 Max with `DS4_QWEN4_HC_COMBINE_NORM=1`. Other devices do not
select BF16 combine-norm even when that variable is set. The Q8 pair's
`ds4_gpu_qwen4_decode_fusions_enabled()` remains unchanged, including the
historical F16 default on M3 Ultra and CUDA. CUDA is not described as
default-disabled; it keeps its previous F16 dispatch and ignores the new
variable.

Update `ds4_gpu.h`'s M3 Ultra decode-default and single-token F16 comments
for the dedicated predicate and BF16 support. Append the new kernel enum and
name at the end of their respective lists to avoid index/name drift.

### Tests and acceptance

- Parameterize the existing exact combine-norm test over F16 and BF16,
  including output guards and both alias rejections. Run it before adding
  BF16 and retain the expected host-rejection failure.
- Capture ordinary decode logits at identical positions before and after.
  Require the same argmax, before→after KL no greater than 0.0000416593,
  and maximum absolute difference no greater than 0.607279. Otherwise stop
  and isolate the regression before updating the PR.
- Assert the predicate is false with `DS4_QWEN4_HC_COMBINE_NORM=0` and true
  with `=1`, then compare the same binary in those modes and the opt-in build
  with Qwen3.8 ds4, llama.cpp Qwen4, original ds4, Q6_K+BF16
  prefill-optimized ds4, and decode-fused ds4.
- Run at least three fresh decode processes per context at 2048 and 8192,
  with identical prompt files, 128 decode tokens, and the pinned llama.cpp
  build/flags. Record per-run values, medians, commit, macOS version, and date.
- Re-run reconstructed native/frontend suites, all portable gates, and
  `ds4-eval` hard-smoke unconditionally.

## Delivery

Export patch `0030` with all required trailers, update the patch ledger and
existing draft PR #50, and rerun its review loop. The user has explicitly
authorized updating and pushing this branch and PR. Keep the PR draft while
the original exact 64-token parity gate remains failed. LM-head and external
MTP work require separate designs.
