# Qwen4-35B M4 HC Up BF16 Gate-Mix Design

Date: 2026-12-05
Branch: `feat/qwen4-35b-ds4`

## Intent

Reduce the remaining ordinary decode gap by optimizing the stock BF16 HC up
projection and gate/mix kernel on M4 Max. Preserve the current lane mapping,
reduction tree, activation math, and output bits. Do not change the GGUF,
prefill, the existing pair-specific path, or any non-HC-up stage.

## Evidence and advice

Current `kernel_qwen4_hc_gate_mix_bf16` costs about 1.47 ms/token. The stock
shape is E=2048, HC=4, rank=256, BF16, normally T=1. Each dispatch reads 4 MiB
of weights and currently computes 2,097,152 `silu(l[r]/hc)` activations although
only 256 distinct values exist: an 8192-fold redundancy. The activation chain
also sits between weight loads and accumulation, limiting memory-level
parallelism.

The generic single-row loop does not simply round a cached `silu(x)` value:
its compiler order is `x = l/hc`, `sig = sigmoid(x)`, then a non-FMA
`(x * weight) * sig` accumulation. Caching only `silu(x)` would make that
rounding unrepresentable. The cache therefore stores both x and sigmoid(x).

DeepSeek advised one additive variant combining:

- a 256-element `float2` (2 KiB) threadgroup cache containing each input x
  and sigmoid(x), preserving the generic single-row rounding;
- depth-8 register prefetch of BF16 weights and cached activations;
- NSG values 4, 8, and 16, selected by measurement;
- the existing lane order and xor reduction tree;
- generic-bitwise tests before any default change.

The expected end-to-end improvement is about 1–3%, not a step change. The 4 MiB
weight stream per dispatch is irreducible.

## Goals

- Add an opt-in BF16 gate-mix kernel using the activation cache and PF8.
- Preserve identical activation expressions, lane mapping, accumulation order,
  xor reductions, sigmoid calls, and final `/hc` operation.
- Cover T=1/2/3 only, with `!pair` required for candidate selection. T>3
  remains unchanged. At T=2, the candidate never replaces the pair kernel. A
  T=2 candidate test uses `DS4_QWEN4_NO_HC_PAIR=1` to compare against the
  existing single-row kernel; the pair kernel and its host configuration remain
  unchanged.
- Measure NSG=4/8/16, then compare the selected variant with the generic path
  in seven interleaved ABBA pairs at 2048 and 8192.
- Promote the default only on M4 Max after bitwise logits and performance gates.

## Non-goals

- No separate pre-activation dispatch, global activation buffer, or critical
  path extension.
- No K-split, vector dot, accumulator splitting, `simd_sum` replacement,
  exp2/tanh/polynomial sigmoid substitution, or activation precision change.
- No prefill, HC down, attention, MoE, GDN, output-head, external-MTP,
  CUDA/ROCm, NAX, or multi-GPU change.
- No claim of exact chat parity, llama.cpp superiority, or production readiness.

## Approaches

1. **Threadgroup activation cache + PF8 + measured NSG (selected).** Reuses the
   existing pair kernel's activation-cache pattern and the F16 prefetch pattern
   while leaving all shared helpers unchanged.
2. Separate per-token pre-activation dispatch. Rejected because it adds 81
   dispatches/token for work the 2 KiB cache already removes.
3. Threadgroup weight staging. Deferred indefinitely as a high-risk rewrite
   with padding/bank-conflict and numerical complexity; not needed for the
   first experiment.

## Kernel and dispatch

Add `kernel_qwen4_hc_gate_mix_bf16_pf` and append its enum/name entry. The host
selects it only when all of the following hold:

- `weight_type == DS4_TENSOR_BF16`;
- `n_embd == 2048`, `n_rank == 256`, `n_hc == 4`;
- `!pair` and `n_tokens <= 3`;
- `ds4_gpu_qwen4_hc_mix_bf16_enabled(...)` is true.

Use `DS4_QWEN4_HC_MIX_BF16=0|1` for explicit A/B and
`DS4_QWEN4_HC_MIX_BF16_NSG=4|8|16` for the geometry sweep. The initial default
is off everywhere and NSG=4 is the initial fallback. After acceptance, the
no-override default is `ds4_gpu_device_is_m4_max()` with the measured NSG value;
explicit 0/1 remains device-independent.

The kernel performs, per token and threadgroup:

1. Fill `threadgroup float2 activated[256]` with
   `x = lo[token*256+r] / (float)hc` and `sig = qwen4_sigmoid(x)` for r in
   `[0,256)` using all threadgroup threads. The grid has exactly n_tokens
   rows, so the token guard remains after this fill/barrier without an
   out-of-bounds read; it must not move before the fill.
2. Execute `threadgroup_barrier(mem_flags::mem_threadgroup)`.
3. Only after the barrier, return for out-of-range token/d.
4. Preserve `s = tiisg/8`, `lane = tiisg%8`, and ascending `r = lane + 8*i`.
5. For each full eight-term round, load eight BF16 weights and eight cached
   `(x, sigmoid(x))` pairs into registers, then compute `t = x*wv[i]`,
   `u = t*sig`, and `acc = acc + u` in ascending order with
   `#pragma clang fp reassociate(off) contract(off)` around the replay. This
   matches the generic single-row's documented non-FMA order; a cached
   post-silu value is explicitly forbidden.
6. Preserve xor 1/2/4 on `acc`, sigmoid times `xn`, xor 8/16, and the final
   `/ (float)hc`.

Use a dynamic `threadgroup float2 *activated [[threadgroup(0)]]`, not a
static array. Pass `n_rank * sizeof(float2)` (2 KiB) as threadgroup memory for
this non-pair candidate.
The host retains the existing generic dispatch whenever the candidate is not
selected. The new helper does not modify `qwen4_silu`, `qwen4_sigmoid`, or the
existing F16/pair kernels.

## Tests and numerical acceptance

Add an Apple-gated BF16 candidate test beside `test_hc_mix_prefetch`. Reuse the
existing fp64 HC oracle and generic-bitwise pattern. Exercise stock 2048/256,
T=1/3 and T=2 with `DS4_QWEN4_NO_HC_PAIR=1`, NSG=4/8/16, output reset, guards,
and enable/device assertions. Reject T=4 and other widths/types. The pair
dispatch is not selected by the candidate and needs no pair-vs-single bitwise
assertion. Save arena/RNG state and free all shadow buffers.

The test initially fails because the predicate does not exist, then passes the
independent and generic-bitwise checks at every variant. Capture fixed
autoregressive logits for generic and selected candidate and require all
248320 values byte-identical, argmax 4105, KL 0, and maximum difference 0.

## Performance acceptance and rollback

- Profile generic and each NSG at 2048 and select the fastest exact NSG.
- Capture a final 50-step generic/selected profile and report the
  `kernel_qwen4_hc_gate_mix_bf16_pf` time separately from production tok/s.
- Run seven interleaved fresh-process ABBA pairs per context with 128 generated
  tokens and identical prompts. `gen_steady_tps` is authoritative.
- Because the expected gain is small, promote only if both medians improve by
  at least 1% and at least 6/7 pairs improve at each context. A slower or mixed
  result stays opt-in or is removed; the threshold is fixed before measuring.
- Compare three final default runs with fresh pinned llama.cpp results. Do not
  claim superiority from an older llama.cpp baseline.
- Keep the old path available with `DS4_QWEN4_HC_MIX_BF16=0`.

## Delivery

Export sequential patches with required trailers, update the patch ledger, and
reconstruct with `ds4-check --model qwen35`. Run native/frontend/session-state
suites, full static gate, portable shell suite, model-free Python with 100%
coverage, non-Apple fallback compile, and `ds4-eval` hard-smoke with regrade.
Run independent structural and correctness reviews, push the authorized branch,
and update draft PR #50 with fresh review evidence. Do not merge or mark ready.
