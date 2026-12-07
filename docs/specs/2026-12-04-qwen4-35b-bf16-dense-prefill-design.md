# Qwen4-35B BF16 Dense Prefill Design

Date: 2026-12-04
Branch: `feat/qwen4-35b-ds4`

## Intent

Reduce the remaining Qwen4-35B prefill gap against llama.cpp by moving stock
BF16 dense projections from row-based GEMV to the existing tiled dense GEMM.
This is an implementation gap, not a ds4 architectural limitation.

Keep the stock GGUF, quantization, decode path, and external-MTP scope
unchanged. Update the existing draft PR with measured speed and an initial
`ds4-eval` quality check.

## Measured reason

After Q6_K MoE tiling, the 2048-token prefill takes about 3162 ms (653.30
t/s median) and llama.cpp takes about 2019 ms (1014.6 t/s median).

| Stage | Milliseconds | Share |
| --- | ---: | ---: |
| HC attention + HC FFN | 1506.5 | 47.6% |
| MoE | 765.6 | 24.2% |
| GDN | 544.3 | 17.2% |
| Full attention | 329.3 | 10.4% |
| PLE | 13.9 | 0.4% |

For prefill (`T > 8`), BF16 `hc_*_up`/`output_hc_up` and `hc_*_down`
projections reach `ds4_gpu_qwen4_multi_gemv_tensor` through `qwen4_gemv_rows`.
Inject tensors and the ≤8-token mixers use fused kernels and are unaffected.
The existing `kernel_qwen4_dense_mm` reads weights once per 32 tokens and
supports F32, F16, and Q8_0. It has no fundamental restriction that prevents
a BF16 input variant; CUDA already accepts BF16 dense GEMM.

As an illustrative target, a 4x HC improvement would reduce total prefill to
about 2032 ms, near llama.cpp. This is not a promised result.

## Goals

- Add BF16 (`type == 30`) to the existing tiled dense-mm host and shader.
- Route prefill-sized BF16 projections through `ds4_gpu_qwen4_dense_mm_tensor`
  inside `qwen4_gemv_rows`, while retaining the row path for decode and small
  batches.
- Preserve the existing F32/F16/Q8_0 dispatch, k-split scratch limits, output
  shapes, and Qwen3.8 behavior.
- Compare before/after logits at a prompt longer than 64 rows and benchmark
  2048/8192-token prefill and decode.
- Run the 12-case `ds4-eval --suite hard-smoke` quality check and report its
  score separately from throughput.

## Non-goals

- GDN/QSA fusion, decode fusion, external MTP, Q8_0 conversion, CUDA/ROCm,
  NAX/raw16, multi-GPU, or any GGUF repack.
- A guarantee of llama.cpp parity or superiority.
- Treating `ds4-eval` as an official leaderboard benchmark; it is a curated
  integration suite.

## Approaches considered

1. **Extend the existing dense-mm tile (selected).** It directly addresses
   the largest remaining stage and reuses current scratch, reduction, and
   output handling.
2. Optimize the existing multi-GEMV row kernel. This could help decode too,
   but does not remove repeated weight reads during large prefills.
3. Convert BF16 weights to F16 at load time. Rejected: it changes stored
   numerics, adds startup work/memory, and violates the unmodified-stock
   approach.

## Design

### BF16 dense-mm input

In `ds4_gpu_qwen4_dense_mm_tensor`, accept type 30 alongside 0, 1, and 8.
`qwen4_expert_row_bytes(30, in_dim)` already supplies the correct 2-byte row
stride.

In `qwen4_dm_stage8`, decode eight BF16 values as F32 using the same
`uint16 << 16` conversion used by the existing BF16 row kernels. Keep F32
activation values and accumulation unchanged. No model-wide conversion or
temporary weight image is created.

### Dispatch

Add a BF16 batch condition in `qwen4_gemv_rows`: when `n_tok > 64` and
`(in_dim % 32) == 0`, call `ds4_gpu_qwen4_dense_mm_tensor` and return on
success. The `DS4_QWEN4_DENSE_MM_LEGACY` switch must retain the old behavior
for A/B checks. If dense-mm rejects the shape, retain the existing checked row
dispatch and its diagnostics.

The `>64` boundary is deliberate: native session batching is capped at 64
rows, so single-stream decode, verify rows, MTP drafts, and batched decode all
remain on their current paths. Only large prefill chunks take the new tile.

### Tests first

- Extend `test_dense_mm` with BF16 weights from `arena_bf16` and an independent
  double reference. Cover T=33, 40, 65, 70, ragged output rows, and k-split cases.
- Add BF16 dense-mm-versus-multi-GEMV benchmark entries at T=256 so the dispatch
  choice has a kernel-level measurement as well as full-model benchmarks.
- Run the new BF16 case before host/shader changes and retain the expected
  `dense mm rejected type 30` failure.
- Re-run the complete reconstructed native model/host/n-gram/kernel/frontend
  suites and all portable gates.
- Capture a 128-token raw-logit dump against the pre-change engine and
  llama.cpp. Require the same argmax, before→after KL no greater than the
  Q6_K comparison's 0.0000689040, and maximum absolute difference no greater
  than its 1.68462. Otherwise stop and isolate the regression before updating
  the PR. Do not claim bitwise preservation.

### Performance and quality evaluation

- Run three fresh ds4 Qwen4 arms at 2048/8192 tokens with 128 decode tokens,
  using the same prompt files as the Q6_K benchmark. Refresh the immediately
  preceding Q6_K and llama.cpp arms in the same session and record commit,
  macOS version, and date for every arm.
- Compare against Qwen3.8 ds4, llama.cpp Qwen4, ds4 before Q6_K tiling, ds4
  with Q6_K tiling, and ds4 with Q6_K+BF16 tiling.
- Pre-flight with `ds4-eval --validate-cases` and one hard-smoke case, then run
  all 12 cases with `--plain --trace`. Use an explicit outer timeout and do not
  retry incomplete cases on the initial run; retry only as a separately labeled
  diagnostic. Report passed/failed/incomplete counts and regrade results. Do
  not hide a quality regression behind a throughput improvement.
- Update the existing draft PR body and rerun the PR review loop because new
  commits will be pushed. Keep the PR draft while the original exact 64-token
  parity gate remains failed.

## Remaining builder choices

The BF16 `>64` boundary preserves every current decode batch. Tile sizes and
k-split policy remain unchanged unless a focused test shows a correctness or
scratch limit issue. GDN/QSA and decode work require separate designs.
