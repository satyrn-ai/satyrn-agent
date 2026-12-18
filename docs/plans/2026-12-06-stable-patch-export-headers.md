# Stable Patch Export Headers Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `ds4-export` produce `[PATCH N]` subjects without source commit IDs and keep earlier patch bytes stable when the series grows.

**Architecture:** Keep the existing candidate-directory transaction. Force Git to number even a single-patch range, normalize only the generated mbox separator and subject prefix, and then run the existing `git am` reconstruction.

**Tech Stack:** Bash 3.2, Git, POSIX `sed`, the repository shell test harness.

**Spec:** `docs/specs/2026-12-06-stable-patch-export-headers-design.md`

## Global Constraints

- Keep numbered filenames and the existing command-line interface unchanged.
- Produce `From Mon Sep 17 00:00:00 2001` without a commit ID.
- Produce `Subject: [PATCH N]` with canonical unpadded decimal `N` and no `/M`.
- Normalize candidate files before reconstruction. Never edit tracked patches in place.
- Preserve author headers, multi-line subjects, patch bodies, and diff content.
- Keep Bash 3.2 and macOS/Linux portability. Do not use `sed -i`.

## Review Focus

- A single-patch range defaults to `[PATCH]`; force numbering and test `[PATCH 1]`.
- A folded subject has continuation lines; test that normalization preserves them.
- The author header starts with `From:`; test that only the mbox `From ` separator changes.
- A patch body can contain header-like text; test that body lines remain unchanged.
- Appending a commit changes Git's default total; compare all earlier patch bytes after another export.

---

### Task 1: Normalize stable export headers

**Files:**
- Modify: `tools/ds4-export.sh:204`
- Modify: `tests/ds4_export_test.sh`
- Modify: `docs/specs/2026-10-24-ds4-patch-series-design.md:246-248`

**Interfaces:**
- Consumes: `ds4_patch_files DIRECTORY`, which returns `DS4_PATCH_FILES` in apply order.
- Produces: `_export_normalize_patch PATCH`, which rewrites one generated candidate to the approved mbox and subject format.

- [x] **Step 1: Write the failing header-format test**

Add `test_export_omits_source_ids_and_patch_totals`. Sync a common-only fixture, set `format.subjectPrefix=RFC`, and export its existing one-commit range. Assert these exact values in `0001-*.patch`:

1. Line 1 is `From Mon Sep 17 00:00:00 2001`.
2. The subject starts with `Subject: [PATCH 1]` and contains no patch total.
3. The original `From: ds4 test <ds4-test@example.com>` author header remains.

- [x] **Step 2: Write the failing append-stability test**

Add `test_export_appending_preserves_existing_patch_bytes`. Export a nine-patch common series, snapshot its patch directory, and append a tenth commit with a long subject that folds. Include body lines that look like an mbox separator and a numbered subject. Export again and assert:

1. Every earlier patch file is byte-identical to its snapshot.
2. The new patch has filename `0010-*.patch` and `Subject: [PATCH 10]` without a total.
3. The folded subject continuation and both body lines remain unchanged.

Register both tests in `DS4_MODULE_TESTS`.

- [x] **Step 3: Run the focused tests to verify RED**

Run:

```bash
bash tests/ds4_tools_test.sh \
  test_export_omits_source_ids_and_patch_totals \
  test_export_appending_preserves_existing_patch_bytes
```

Expected: both tests fail because the mbox separator contains a commit ID and the subject contains `/M` or lacks `N` for a single patch.

- [x] **Step 4: Implement candidate normalization**

Change the `format-patch` invocation to include `--numbered` and `--subject-prefix=PATCH`. Add `_export_normalize_patch PATCH` in `tools/ds4-export.sh` and apply it to every generated candidate before `ds4_clone_at_pin`.

Use portable `sed` expressions and a temporary sibling file:

- On line 1 only, remove exactly 40 lowercase hexadecimal characters and their trailing space after `From `.
- Before the first blank line only, replace `Subject: [PATCH N/M]` with `Subject: [PATCH N]`. Capture `N` after any leading zeroes so it uses canonical unpadded decimal form.
- Require the exact mbox separator and a `[PATCH N]` subject after normalization.
- Rename the temporary file over the candidate only after `sed` and both header checks succeed.

- [x] **Step 5: Run the focused tests to verify GREEN**

Run the command from Step 3. Expected: both tests pass.

- [x] **Step 6: Update the governing patch-series documentation**

In `docs/specs/2026-10-24-ds4-patch-series-design.md`, state that exported subjects use `[PATCH n]` without a total and that mbox separators omit local commit IDs. Do not rewrite historical plans or validation reports.

- [x] **Step 7: Run the complete portable shell suite**

Run:

```bash
devenv shell -- bash tests/ds4_tools_test.sh
```

Expected: `52 passed, 0 failed`.

- [x] **Step 8: Run the complete static gate**

Run:

```bash
devenv shell -- uv run --frozen prek run --all-files --show-diff-on-failure
```

Expected: every hook passes. If a hook formats a file, rerun the focused tests and shell suite.

- [x] **Step 9: Commit**

```bash
git add tools/ds4-export.sh tests/ds4_export_test.sh \
  docs/specs/2026-10-24-ds4-patch-series-design.md \
  docs/plans/2026-12-06-stable-patch-export-headers.md
git commit -m "fix(ds4): stabilize exported patch headers"
```
