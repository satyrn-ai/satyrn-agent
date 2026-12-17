# Qwen4-35B Q6_K MoE Prefill Design

Date: 2026-12-04
Branch: `feat/qwen4-35b-ds4`

## Intent

Reduce Qwen4-35B-A3B Q4_K_M prefill time on the single Apple M4 Max without
changing the GGUF, quantization, model shape, or decode/MTP behavior.

The baseline is intentionally not described as fully correct: exact 64-token
llama.cpp chat parity is still failing. This optimization must publish its own
before/after logits and must not hide that outstanding correctness issue.

## Measured reason

The existing `DS4_QWEN4_TIMING=2` run over the same 2048-token benchmark input
reports:

| Stage | Milliseconds |
| --- | ---: |
| PLE | 16.9 |
| HC attention | 751.3 |
| GDN | 551.6 |
| Full attention | 345.4 |
| HC FFN | 756.2 |
| MoE | 9238.5 |

The 20 layers whose routed down weights are Q4_K already use the tiled MoE
path. Their detailed profiles total 375.711 ms. The other 20 layers use Q6_K
routed down weights and fall back to per-(token,slot) row kernels. Their
estimated total is 8862.789 ms, about 76% of the complete measured prefill.
Q4_K and Q6_K down layers alternate through the file; this is not an
all-Q6_K checkpoint.

Evidence: `performance/prefill-profile.log` and
`performance/prefill-summary.json` under the Qwen4 evidence root.

## Goals

- Route stock Q6_K routed-down tensors through the existing MoE tiled GEMM.
- Reuse the packed Q6_K dequantization arithmetic already proven by the dense
  Q6_K prefill kernel rather than adding a slow per-byte tile implementation.
- Preserve list routing, token/expert tails, shared experts, output guards, and
  the existing Q4_K path.
- Use the simdgroup path on every device. Keep Q6_K out of the Metal
  tensor-op NAX admission (`qwen4_moe_mm_nax`) because that path has no
  validated Q6_K raw16 implementation in this scope.
- Measure the same 2048/8192-token arms after the change and report median
  prefill/decode throughput plus parity changes.

## Non-goals

- BF16 dense tiling, M4 decode-fusion changes, external MTP, Q8_0 conversion,
  CUDA/ROCm work, multi-GPU work, and any GGUF repack.
- A claim of exact llama.cpp parity or a fixed throughput target before
  measurement.
- Changing ordinary decode selection or MTP acceptance behavior.

## Approaches considered

1. **Q6_K MoE tile first (selected).** It addresses the measured 76% stage and
   reuses the existing tile/routing architecture. BF16 and decode work remain
   separate follow-ups.
2. BF16 dense tile first. HC attention plus HC FFN costs about 1.51 seconds,
   substantial but much smaller than the Q6_K fallback.
3. M4 decode fusion first. Decode is GPU-bound (20.295 ms after warm-up), but
   the stock BF16/Q6_K types do not satisfy the existing F16/Q8_0 fusion
   gates, so this is a separate kernel task rather than a quick configuration
   change.

## Design

### Type admission

Add Q6_K to `qwen4_expert_type_has_mm()` on Apple builds only, and add type 14
to both Metal entry-point allowlists in `ds4_metal.m` (mid and down). Both
sides are required: enabling the graph predicate without the host allowlist
would select the `mm` branch and fail with no row-kernel fallback. Keep the
CUDA selection unchanged because CUDA work is out of scope. Gate/up remain
Q4_K in the stock model.

### Simdgroup dequantization

Add a Q6_K branch to `qwen4_mm_stage16()` for both mid and down tiles. Use
`sb = b / 8`, advance the row by `sb * 210`, and compute the superblock-local
group as `il = (b % 8) * 2 + (quarter0 >> 1)`. Port the packed word-load
arithmetic from `dequantize_q6_K_packed()` and write `dst[4*i + j]` in that
function's byte-lane order. Do not use the scalar per-value row dot in the
tile loop.

### Tensor-op admission

Leave `qwen4_moe_mm_nax` unchanged: it already excludes type 14, so Q6_K uses
the simdgroup tiles on all devices. Do not modify `qwen4_raw16` and do not
claim M5/NAX coverage. Type 14 must never enter the MXFP4 fallback.

### Tests first

- Enable the stock-shaped `test_moe_types` tiled case for Q4_K gate/up plus
  Q6_K down at T=1, 2, 8, and 9, with its independent reference.
- Add Q6_K down to `test_moe_mm_tiles_exact`, using a 768-wide down input
  (three superblocks), independent double-precision references with bounded
  error checks, full and partial tiles, NT/tail controls, and output guards.
  Do not enable NAX for Q6_K.
- Run the new tests before implementation and retain the failure logs.
- After implementation run the complete Qwen model/host/n-gram/kernel and
  frontend suites, the portable static/shell/Python gates, and patch
  reconstruction with `ds4-check --model qwen35`.

### Live verification and delivery

- Compare pre- and post-change raw logits at the fixed `colors` position and
  the autoregressive divergence position. Report deltas; do not call the
  existing parity failure fixed unless the original 64-token cases actually
  pass.
- Run three fresh 2048 and 8192 prefill/decode benchmarks against the recorded
  baseline medians (175.01/173.98 prefill, 46.27/44.46 decode).
- Export a new patch with `Upstream`, `Retire-when`, and `Carried-commits`
  trailers and reconstruct it. After final verification, push the branch and
  open an English draft PR with the four-arm benchmark comparison, as
  explicitly authorized by the user on 2026-12-04. Do not mark it ready or
  merge it.

## Remaining builder choices

Tile sizes and environment-controlled tuning stay unchanged unless the new
Q6_K measurements show a specific need. Any BF16 follow-up requires a new
measurement and design decision rather than being folded into this patch.
