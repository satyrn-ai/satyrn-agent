# Stable patch export headers design

Date: 2026-12-06

## Intent

`ds4-export` regenerates every patch in the selected directory. The default
`[PATCH N/M]` subject changes all earlier patches when the series grows. Local
commit IDs in the `From` header also tie patch bytes to local history.

This change makes patch headers stable when a developer appends a commit. It
also removes local commit IDs from the exported files.

## Goals

- Keep the existing numbered filenames, such as `0001-topic.patch`.
- Change each subject prefix from `[PATCH N/M]` to `[PATCH N]`. Use canonical
  unpadded decimal numbers so a 9-to-10 append does not change earlier subjects.
- Remove the commit ID from each mbox `From` separator. Keep the separator
  and its fixed date.
- Leave earlier patch files byte-identical when a new commit extends the series.
- Preserve the existing export transaction and `git am` round-trip check.

## Non-goals

- Do not preserve source commit IDs in exported patches. The existing
  `Carried-commits` trailers retain provenance where the series provides it.
- Do not keep patch bytes stable after edits, reordering, or rebasing of earlier
  changes. Those operations change the patches themselves.
- Do not change filename numbering, patch ordering, or the command-line
  interface.

## Constraints

- Keep the exporter compatible with Bash 3.2 and the existing portable tools.
- Normalize only generated candidate files. Do not edit tracked patches in
  place.
- Preserve multi-line subjects and all other patch headers and content.
- Pass `--subject-prefix=PATCH` so user Git configuration cannot change the
  exported format, and reject unexpected normalized headers.
- Run the normal candidate reconstruction before replacing the owned directory.

## Approaches

### Keep Git's default headers

`git format-patch --no-numbered` removes the complete sequence number and
produces `[PATCH]`. This does not meet the requested `[PATCH N]` format.

### Normalize generated headers and omit commit IDs

Generate candidates with Git's standard headers. Then remove the commit ID
from the first mbox `From` line and remove only `/M` from the first
`Subject: [PATCH N/M]` line in each candidate. The resulting separator is
`From Mon Sep 17 00:00:00 2001`. This keeps the requested patch number, omits
local commit IDs, and preserves the conventional message boundary. This is the
selected approach.

### Preserve old patch files and generate only the tail

Incremental export could avoid rewriting earlier files, but it would complicate
the transaction and range checks. Normalizing all candidates gives the same
append stability without changing the export model.

## Implementation and tests

Add the header normalization to `tools/ds4-export.sh`. Update the patch-series
documentation to describe the new default format.

Add a regression test that exports a series, appends a commit, and exports it
again. The test must prove these behaviors:

1. Every mbox `From` line omits the source ID and retains the fixed date.
2. Every subject uses `[PATCH N]` without a total, including when the user
   configures a non-default `format.subjectPrefix`.
3. The earlier patch files remain byte-identical after the second export.
4. The new patch uses the next filename and subject number.
5. The exported series still reconstructs the source tree.

Run the focused export test, the complete shell suite, and the full static gate.
