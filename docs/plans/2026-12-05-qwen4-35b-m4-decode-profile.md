# Qwen4-35B M4 Decode Hotspot Profiling Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Attribute ordinary Qwen4 decode GPU time at 2048 and 8192 context tokens and select one evidence-backed Metal kernel for the following optimization plan.

**Architecture:** Use the existing Metal encoder-timestamp diagnostic without changing production dispatch. A deterministic evidence-side parser validates timeline coverage and maps each encoder to a graph stage; the resulting measurements drive a specific follow-up kernel design and implementation plan.

**Tech Stack:** Python 3 standard library, existing ds4 Metal encoder timeline, `ds4-bench`, stock Qwen4 GGUF, Markdown evidence.

**Spec:** `docs/specs/2026-12-05-qwen4-35b-m4-decode-hotspot-design.md`

## Global Constraints

- Worktree: `/Volumes/WD_Black_SN8100/work/satyrn-agent/.worktrees/qwen4-35b-ds4`.
- `$E` means `/Users/koudai/work/satyrn-handoff/evidence/qwen4-35b`; output goes to `$E/performance/decode-hotspot`.
- This plan does not change engine/runtime code, prefill, stock GGUF, external MTP, CUDA/ROCm, NAX, or multi-GPU behavior.
- Before every build/model run, save `lsof | grep -E '\.gguf|libds4'` and stop if it is nonempty. Run one model process at a time with `timeout -k 10`; never use `--raw-prompt`.
- Use the current default binary, unmodified stock model, and the existing prompt files `$E/benchmarks/prompt-2048.txt` and `prompt-8192.txt`.
- All repository docs, evidence, commits, and summaries are English; chat responses are Japanese.

## Review Focus

- Malformed or cross-batch `B`/`E` records: parser rejects them instead of silently mixing tokens.
- Unknown kernels or grids: remain `unknown` and fail the 5% attribution gate rather than being guessed into a stage.
- Overlapping/missing timestamps: reconciliation fails instead of producing negative or imaginary stage time.
- Output head versus other dense Q6_K calls: match the final stock 248320-row grid, not just the shared kernel name.
- Warmup/prefill pollution: validate the two command buffers per decode step
  and select complete steps after prefill, with at least 50 per context.

---

### Task 1: Deterministic timeline parser and validation

**Files:**
- Create: `$E/performance/decode-hotspot/analyze_timeline.py`
- Create: `$E/performance/decode-hotspot/test_analyze_timeline.py`
- Create: `$E/performance/decode-hotspot/fixtures/valid.timeline`

**Interfaces:**
- Consumes: existing `B <seq> <n_encoders> <gpu_start_ns> <gpu_end_ns>` and `E <seq> <idx> <start_ns> <end_ns> <dur_us> <gap_us> <caller> <n_dispatch> <tg> <tpt> <kernel>` records.
- Produces: CLI `python3 analyze_timeline.py --timeline FILE --stage-map FILE --decode-steps N --output FILE`; JSON contains per-context decode-step count, median GPU span, seven per-step stage medians/shares, unknown share, reconciliation error, and raw per-kernel totals.

- [ ] **Step 1: Write failing parser tests**

Use `unittest`. Cover a valid two-batch/one-decode-step fixture; malformed record rejection; a batch-sequence mismatch or restarted sequence; multiple timeline headers; an unknown kernel; unknown time above 5%; attributed time plus head/inter-encoder/tail gaps outside the command-buffer GPU span by more than 10%; fewer than the requested decode steps; and two identical dense Q6_K kernel names where only `tg=62080x1x1` is `output_head`. Add identical `ple_key`/`attn_q` grids and the duplicated HC-mix triple, proving that only their positions in the per-layer template distinguish `ple` from `attn` and `hc_attn` from `hc_ffn`. Assert exact durations and stage assignments from the fixture.

- [ ] **Step 2: Run tests and verify RED**

Run:

```bash
python3 -m unittest -v "$E/performance/decode-hotspot/test_analyze_timeline.py"
```

Expected: import failure because `analyze_timeline.py` does not exist. Save `tests-red.log`.

- [ ] **Step 3: Implement the parser and summary**

Implement strict token/field parsing, one-header/monotonic-sequence validation, ordered batch assembly, and finite nonnegative durations. A decode step is exactly the two consecutive command buffers produced by the default `flush_layer=2`: batch A contains the PLE records and no output head, while batch B contains exactly one `tg=62080x1x1` output-head record. Sum A+B for every stage before taking medians; select the last requested number of complete decode steps so prefill and warmup cannot pollute the result.

The stage map contains an ordered 40-layer stock-template sequence plus separate linear, PLE-linear, and full-attention record templates. Match the whole record sequence, using kernel/grid/caller constraints and position. The first HC-mix triple in a layer is `hc_attn`, the second is `hc_ffn`; the PLE prefix exists only at layer 1; MoE reduce terminates each layer. Reject missing, extra, reordered, or ambiguous records rather than mapping them by name alone. Preserve genuinely unmapped time as `unknown`.

For each batch define accounted time as the union of encoder timestamp
intervals (so concurrent encoders are counted once) + head/tail margins +
reported gaps on nonoverlapping transitions; require it to reconcile with the
GPU span within 10%. Allow at most 100 ns timestamp rounding. A margins-only
mismatch is a measurement artifact, not a stage-mapping error. Require unknown
below 5%, return nonzero with a clear reason on any failed gate, and emit
median per-decode-step values plus raw per-kernel totals.

- [ ] **Step 4: Run tests and verify GREEN**

Run the same unittest command. Expected: all focused tests pass. Save `tests-green.log`; retain the RED log.

### Task 2: Capture and reconcile both decode timelines

**Files:**
- Create: `$E/performance/decode-hotspot/stage-map.json`
- Create: `$E/performance/decode-hotspot/timeline-2048.txt`
- Create: `$E/performance/decode-hotspot/timeline-8192.txt`
- Create: `$E/performance/decode-hotspot/summary-2048.json`
- Create: `$E/performance/decode-hotspot/summary-8192.json`
- Create: `$E/performance/decode-hotspot/PROFILE.md`

**Interfaces:**
- Consumes: Task 1 CLI and existing `.ds4/tree/ds4-bench`.
- Produces: validated raw timelines, reproducible stage mapping, and comparable seven-stage profiles for both contexts.

- [ ] **Step 1: Verify the current binary and capture 2048**

Check that `.ds4/tree/ds4-bench` corresponds to the clean current engine tree; rebuild with `devenv shell -- make -C .ds4/tree ds4-bench` only if needed, after the holder check. Save the command, parent/scratch commits, model checksum already recorded in prior evidence, OS, and device in `environment.txt`.

Run after removing any previous timeline (the engine opens it in append mode)
and explicitly unsetting variables that change the two-buffer decode structure:

```bash
unset DS4_QWEN4_TIMING DS4_QWEN4_FLUSH_LAYER
rm -f "$E/performance/decode-hotspot/timeline-2048.txt"
DS4_METAL_ENCODER_TIMELINE="$E/performance/decode-hotspot/timeline-2048.txt" \
  timeout -k 10 300 .ds4/tree/ds4-bench \
  -m /Users/koudai/models/Qwen4-35B-A3B-Q4_K_M.gguf \
  --backend metal --prompt-file "$E/benchmarks/prompt-2048.txt" \
  --ctx-start 2048 --ctx-max 2048 --step-incr 2048 --gen-tokens 128 \
  --csv "$E/performance/decode-hotspot/profile-2048.csv"
```

Save stdout/stderr and the pre-run holder log. Expected: exit 0, one 2048 row, and timeline support (no unsupported-device error).

- [ ] **Step 2: Build the complete stage map**

List unique kernel/grid/caller combinations in graph order, then encode the
positional templates described in Task 1. Use the stock trunk sequence: PLE
only at layer 1, full attention at layers 3, 7, 11, 15, 19, 23, 27, 31, 35,
and 39, and linear attention otherwise. Map records against
`qwen4_graph_forward_tokens()` and its wrappers. Use exact kernel/grid rules
within each positional template where one kernel serves multiple stages.
Record the source basis for every nontrivial mapping in `PROFILE.md`; do not
hide residuals in a catch-all rule.

- [ ] **Step 3: Validate the 2048 profile**

Run the Task 1 CLI with `--decode-steps 50`. Expected: exactly 50 selected decode steps (100 command buffers), the required PLE/head structure in every step, a fully matched 40-layer positional template, unknown below 5%, and reconciliation error within 10%. If either numeric gate fails, distinguish mapping errors from timestamp/margin artifacts; correct parser or mapping bugs with a failing fixture first and recapture only if the raw timeline is inadequate.

- [ ] **Step 4: Capture and validate 8192**

Repeat the holder check and model command with `prompt-8192.txt`, `--ctx-start 8192 --ctx-max 8192`, and separate timeline/CSV/log paths. Unset the same two variables and `rm -f` the 8192 timeline before capture. Reuse the same mapping and validation gates. Do not run the two model processes concurrently.

- [ ] **Step 5: Write the profile report**

Include both tables in milliseconds and percent, MoE substage and raw per-kernel rankings, gaps/unknown/reconciliation values, steady decode tok/s as context only, and all commands. Explicitly state that encoder timestamps are diagnostic and are not production A/B evidence.

### Task 3: Select one kernel and write its implementation plan

**Files:**
- Modify: `docs/specs/2026-12-05-qwen4-35b-m4-decode-hotspot-design.md`
- Create: `docs/plans/2026-12-05-qwen4-35b-m4-decode-<selected-kernel>.md`
- Modify: `$E/performance/decode-hotspot/PROFILE.md`

**Interfaces:**
- Consumes: validated 2048/8192 summaries and pinned llama.cpp reference source.
- Produces: a concrete single-kernel addendum and a separate TDD implementation/benchmark plan; no kernel implementation in this profiling plan.

- [ ] **Step 1: Apply the selection rule**

Rank the 2048 stages and select the largest stage whose 8192 share is at least 10%. If that stage is below 15% at 2048, keep it and record why the bounded experiment is still justified. Stop only when no stage reaches 10% at 8192; report that disagreement for separate context-specific designs. Within the selected stage, choose one kernel/substage with a concrete bounded difference from pinned llama.cpp; do not bundle adjacent kernels.

- [ ] **Step 2: Write the design addendum**

Name the exact current and reference functions, shapes/dispatch predicate, current algorithm, proposed algorithm, old-path environment override, M4 Max-only default rule, independent numerical oracle, guard/alias/tail cases, logit thresholds, and seven-pair ABBA acceptance gate. Include measured shares and the expected upper bound from the profile.

- [ ] **Step 3: Write the follow-up implementation plan**

Use the repository plan format with exact files, interfaces, failing tests, minimal implementation, numerical validation, performance commands, full gates, patch export/ledger, review, and PR delivery. Do not leave the kernel name or test API to be discovered during implementation.

- [ ] **Step 4: Review and commit the planning documents**

Run the required fresh-context plan reviewer on the selected-kernel plan. Fix evidence-backed findings, then commit the design addendum and follow-up plan separately from later runtime changes. Run the full static gate after the doc changes and leave the worktree clean.
