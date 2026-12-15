# Qwen4 GDN Front Thread Count Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Adopt 512 GDN front threads on M4 Max only after exact numerical and small-change production gates pass.

**Architecture:** Change one no-override host default, retain the explicit environment rollback, and reuse the current shader and all numerical oracles. No new kernel or model family is admitted.

**Tech Stack:** C99/Objective-C host, existing Metal shader, Python 3 benchmark scripts, devenv + uv.

**Spec:** `docs/specs/2026-12-05-qwen4-35b-m4-gdn-front-threads-design.md`

## Global Constraints

- Work in `.worktrees/qwen4-35b-ds4`; keep stock GGUF and llama.cpp checkout unchanged.
- `E=/Users/koudai/work/satyrn-handoff/evidence/qwen4-35b`; fixed IDs are `$E/parity/chat-logits/teacher-forced-ids.txt`.
- Check `lsof | grep -E '\.gguf|libds4'` before every build/model run; one model process with `timeout -k 10`.
- Use TDD. Initial implementation changes no default until the measured decision test has failed first.
- Require 248,320/248,320 logits byte-identical, token IDs identical, argmax 4105, KL 0, and max difference 0.
- Promotion requires at least 0.2% median improvement and 6/7 wins at both contexts in seven fresh-process ABBA pairs.
- Keep PR #50 draft and all documentation/evidence English.

## Review Focus

- A host default can accidentally affect M5/other devices: Task 1 pins the device predicate and explicit 256 rollback.
- A renamed or relabeled benchmark can miss the actual geometry: Task 1 requires timeline tpt=512x1x1 and the same kernel name.
- The small expected delta invites post-hoc threshold changes: Task 1 applies the predeclared 0.2%/6-of-7 gate without modification.

**Status:** Implemented and promoted on M4 Max as patch 0054. Final logits are bitwise exact; ABBA passed both contexts; 55 patches reconstruct after the review-driven flatten in patch 0055. Full gates are in the evidence; independent review precedes publication.

---

### Task 1: Numerical gate and measured default decision

**Files:**
- Modify on promotion: `.ds4/tree/ds4_metal.m`
- Modify: `.ds4/tree/ds4_gpu.h`
- Modify: `.ds4/tree/tests/test_qwen4_kernels.c`
- Modify: `docs/specs/2026-10-24-ds4-patch-series-design.md`
- Create: `$E/performance/gdn-front-threads/compare_raw_logits.py`
- Create: `$E/performance/gdn-front-threads/run_benchmark.py`
- Create: `$E/performance/gdn-front-threads/VALIDATION.md`
- Export on promotion: `patches/qwen35/0054-qwen4-use-512-GDN-front-threads-on-M4-Max.patch`

**Interfaces:**
- Consumes: existing `DS4_QWEN4_GDN_FRONT_THREADS`, current M4 default 256, and existing GDN kernel tests.
- Produces: M4-only default 512 on success; explicit 256 rollback; raw evidence and rejection/promotion record.

- [ ] **Step 1: Prove numerical equality at explicit 256 and 512**

Build the current `ds4_prompt_logits` and run both explicit geometry arms on the fixed IDs. Require byte-identical tokens/logits, argmax 4105, KL 0, and max difference 0. Run the focused GDN tests before changing any default.

- [ ] **Step 2: Add the failing default assertion**

Add a native predicate test asserting the no-override GDN front default follows M4 Max with 512 while explicit 256 remains 256. Add `uint32_t ds4_gpu_qwen4_gdn_front_threads(void)` in ds4_gpu.h with a non-Apple stub returning 256; the accessor reads the environment on every call. Require `unsetenv` before the no-override assertion and run `DS4_TEST_QWEN4_DECODE_FUSIONS=1 ./tests/test_qwen4_kernels` from `.ds4/tree`. Expect RED only on M4 Max; other devices have no intended change. Keep `ds4_gpu_env_u64(name, default, 96,1024)` and dispatch `/32*32` rounding. Document/assert that below-minimum 64 falls back to the device default, which is 512 after promotion.

- [ ] **Step 3: Change only the no-override M4 default**

Set the accessor default to `ds4_gpu_device_is_m4_max() ? 512u : (ds4_gpu_device_is_m5_apple_silicon() ? 1024u : 256u)` and route the existing dispatch through it. Preserve explicit valid values. Run focused and full native suites; expect GREEN.

- [ ] **Step 4: Run production ABBA and apply the gate**

Run seven fresh-process interleaved pairs per context, 128 decode tokens, no timeline/timing/flush environment. Both arms explicitly select their thread count, so only 256 versus 512 differs. `gen_steady_tps` is authoritative; keep all outliers. Record the predeclared ceiling: 43.45 µs/token is about 0.3% of the current step. A sub-threshold result is rejection of this default, not proof that 512 is slower.

Before ABBA, capture separate 2048 timelines for explicit 256/512 and assert every GDN front record has `n_dispatch=1`, `tg=16x1x1`, and `tpt=256x1x1` or `512x1x1`, respectively. Record per-token totals near the existing 424/381 µs profiles. Save the production summary and timeline validation separately.

If both contexts pass 0.2% and 6/7, export patch 0054, update the ledger, and run `tools/ds4-check.sh --model qwen35` before committing the parent. Otherwise revert the default change and record rejection without exporting a default patch.

- [ ] **Step 5: Complete final evidence and review**

Repeat final-default logits, run three fresh defaults and fresh llama.cpp pairs, then full static/shell/Python/native/non-Apple gates and ds4-eval/regrade. Write VALIDATION.md, update the main spec and PR evidence, run fresh structural/correctness and PR reviews, push only the reviewed draft, and never merge or mark ready.
