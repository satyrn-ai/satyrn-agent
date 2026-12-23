# Satyrn Qwen4 upstream migration design

| | |
| --- | --- |
| Date | 2026-12-18 |
| Status | Approved for implementation by the PR #63 implementation request |
| Upstream | `https://github.com/antirez/ds4.git` at `f9d70f7b2b962523c4d93624d1ff1651153031df` |
| Source plan | [PR #63](https://github.com/satyrn-ai/satyrn-agent/pull/63) |
| Companion stack | ds4-py `qwen4-upstream/01-abi` → `02-thinking-sampling` → `03-embedded-mtp` |

## 1. Intent

Remove Satyrn's duplicate core Qwen4-35B implementation by moving to the
reviewed upstream pin while preserving dense qwen35, DFlash, Bonsai, and only
those custom changes with a current correctness or measured performance
justification. Native patch reconstruction and ds4-py adoption are separate
stacked pull requests.

## 2. Goals and non-goals

### Goals

- Preserve the old pin, tree IDs, refs, patch ledger, and check evidence before
  migration.
- Classify every audited patch as `subsumed`, `carry`, `defer`, or `unrelated`
  with pristine-upstream evidence and test results.
- Rebuild the patch series through `ds4-sync` and `ds4-export`; never
  hand-edit generated patches.
- Adopt the upstream Qwen4 BF16-n-gram model artifact and explicit variant
  identities.
- Update to a merged ds4-py companion commit without duplicate CLI options or
  a false claim that Qwen4 MTP is active.

### Non-goals

- Bulk-porting M4 Max optimizations without new measurements.
- Promising the old Q5_0-n-gram Qwen4 artifact after migration.
- Routing upstream Qwen4 through Bonsai `MTPStep` or DFlash selection.
- Removing Qwen3.8, dense qwen35, DFlash, or Bonsai support.
- Permanent dependencies on unmerged ds4-py branches.
- Treating portable tests as live native acceptance.

## 3. Approaches

### 3.1 Rebase topical commits and re-export each owned range — selected

Materialize the complete old series as linear commits, preserve its refs and
tree IDs, then create a clean scratch history at the reviewed upstream. Drop
subsumed Qwen4 topics, defer unmeasured optimizations, and rebase required
correctness fixes and all unrelated dense/Bonsai work individually. Export
common and qwen35 ranges through the existing tools and reconstruct every
prefix from pristine clones.

This keeps provenance and makes each conflict a deliberate semantic decision.
A textual patch delete or bulk `git am -3` cannot establish that result.

### 3.2 Delete Qwen4 0019–0055 as one block — rejected

The range mixes core support, correctness hardening, compatibility behavior,
and optimizations. Upstream adoption must be audited per patch.

### 3.3 Carry every old optimization first — rejected

Source similarity is not a performance measurement on the new upstream.
Unmeasured M4 Max work is deferred with a follow-up benchmark record.

## 4. Patch disposition policy

The migration report is
`docs/reports/2026-12-18-qwen4-upstream-patch-retirement.md`. It contains one
row for every old common patch and old qwen35 0001–0102, with explicit old ID,
disposition, new ID or removal, replacement PR, evidence, and result columns.
The preserved old ledger is completeness-checked before mutation; after
renumbering/export, every old ID maps exactly once and every new file maps
back to an old ID or a documented new migration commit. Later Bonsai patches
are `unrelated` unless a specific upstream conflict requires a recorded
carried resolution.

- `subsumed`: pristine upstream implements the same contract; cite function,
  test, or source behavior and remove the old topic.
- `carry`: upstream lacks a required correctness or compatibility contract;
  rebase the smallest topical commit and add a reconstruction/native test.
- `defer`: the topic is an optimization or old-artifact feature without new
  acceptance evidence; omit it and record exact benchmark/follow-up needs.
- `unrelated`: dense qwen35, DFlash, Bonsai, or shared host behavior remains
  necessary independently of Qwen4 adoption.

Qwen4 core model/tokenizer/chat/embedded-MTP topics are expected to be
`subsumed`. Q5_0 n-gram support for the old artifact is `defer`. M4 Max
Q6_K/Q4_K/BF16 kernels and default gates are `defer` until measured against
the new upstream. PLE validation, duplicate fused-entry rejection, legacy
Qwen3.8 escaping, compact thinking, and tool-role behavior require explicit
upstream comparisons; missing required validation or non-Qwen4 compatibility
is a small `carry`, not an assumed deletion.

If common becomes empty, allow empty only for that owned common directory,
skip zero-path `git am`, update sync/check/export callers, and keep missing
paths and empty model directories failing. The current upstream inspection
indicates that host extensions and Metal language fixes remain absent, so the
likely audited result retains common and makes this tooling branch
unnecessary.

## 5. Model artifact migration

The supported upstream-tested Qwen4 target is:

```text
Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf
```

It stores the BF16 n-gram table expected by reviewed upstream. The old
`Qwen4-35B-A3B-Q4_K_M.gguf` stores Q5_0 n-grams and has a different tensor
layout. It is not a supported compatibility promise after this migration.
README, development/specification notes, and native acceptance reports name
the artifact explicitly and record its source revision and SHA-256 when live
evidence is available.

No automatic conversion or silent fallback to the old artifact is added.

## 6. Variant identity and model policy

Reviewed upstream owns `DS4_VARIANT_QWEN4_35B=7`. The rebased dense series
assigns `DS4_VARIANT_QWEN35=8` and preserves `DS4_VARIANT_BONSAI25=9` unless a
documented native constraint requires another explicit value. The generated
patch history and header are authoritative; Python does not retain the old
numeric mapping.

`ModelFamily` gains `QWEN4_35B` and maps the rebased values explicitly:

| Native variant | Satyrn family |
| ---: | --- |
| 7 | Qwen4-35B |
| 8 | dense qwen35 |
| 9 | Bonsai 2.5 |

Unknown values fail. `test_config_io.py`, the model-free native harness,
scenario schema, and regenerated scenario types cover all three and a raw
unknown variant. The harness maps Qwen4=7, qwen35=8, Bonsai=9 so existing
Bonsai scenarios cannot silently become dense. Native tests assert the numeric
constants in the rebased header and the Python mapping against that contract.

For Qwen4, `ReasoningEffort.XHIGH` maps to `ThinkMode.MAX` because upstream
renders xhigh only for MAX; Bonsai retains its existing XHIGH→HIGH mapping.
Qwen4 MEDIUM maps to MEDIUM, and explicit incompatible think/effort
combinations retain their existing validation.

Qwen4 uses ds4-py's native thinking/sampling/template support. Resolve the
model family before sampling ownership. For Qwen4, use ds4-py's resolved policy
plus only explicit Satyrn overrides. Dense qwen35 and Bonsai retain their
native `ds4_engine_sampling_defaults` extension defaults plus explicit
overrides. Narrow any retained qwen35 0004 sampling branch so its dense/Bonsai
defaults do not apply to upstream Qwen4 merely because
`ds4_engine_is_qwen4(e)` is true. Presence penalty remains in the shared
ds4-py policy for every family.

Satyrn installs its think-budget logits hook on each configured round. The
`RuntimeController` passes the actual family into policy resolution and has an
explicit Qwen4 branch: no DFlash automatic selection and no Bonsai `MTPStep`.
Explicit `--embedded-mtp` selects ds4-py's native `SpeculativeStep` only when
the native speculative symbol exists and draft capacity is greater than one;
open configured think-budget regions, raw/no-stream rounds, and capability
misses use plain decode. Satyrn's separate external-draft `--mtp on` and
`/mtp on` remain rejected for Qwen4; default/off and `--mtp auto` do not enable
either path. Do not report MTP active from options, `EngineInfo`, or timing;
only actual `SpeculativeStep` selection with multi-token native returns is
evidence of active cooperative MTP.

Bonsai retains its separate tri-state `--mtp` and `MTPStep`; dense qwen35
retains DFlash. The families never share acceptance counters or decode-step
selection merely because both use native speculative features.

## 7. Stacked delivery and dependencies

The local `gh stack` is:

```text
main
└─ qwen4-upstream/04-native-patches
   └─ qwen4-upstream/05-ds4py-adoption
      └─ qwen4-upstream/06-cooperative-mtp
```

PR 4 contains the native pin, patch audit/reconstruction, variant migration,
artifact documentation, and the initial Qwen4-MTP rejection that prevents a
false active claim until the cooperative predicate lands. Its native build uses
the external ds4-py PR 1 checkout and records that dependency; it does not
change the permanent Python pin.

PR 5 starts only after ds4-py PRs 1–3 merge. It updates `pyproject.toml` and
`uv.lock` to the merged commit and changes `SatyrnAgentExtension.open_session`
and `satyrn_agent.open` to carry the distinct boolean. It initially rejects
rather than forwards explicit Qwen4 embedded MTP, while preserving
non-Qwen4/default-off forwarding and avoiding duplicate Satyrn `--mtp`; PR 6
replaces that rejection with the cooperative predicate. It preserves the
per-family sampling ownership above, updates scenarios and native E2E coverage,
and retains the 100% branch/line coverage gate.

PR 6 (PR #72) enables cooperative Qwen4 MTP: explicit `--embedded-mtp` selects
ds4-py's `SpeculativeStep` only when the native speculative symbol exists and
draft capacity is greater than one, with plain decode for open configured
think-budget regions, raw/no-stream rounds, and capability misses. The stacked
PR used temporary ds4-py PR #73 head
`0298effe5ded6389128d5e5503e19633ac56a5bf` for validation and could not merge
before ds4-py #73. Ds4-py #73 subsequently merged as
`fb813a8eef1d5f2c444bedc84b5bc289e81eb7be`; the mainline integration ports the
net PR 6 change onto Satyrn main and adopts that merged commit.

## 8. Verification and evidence

Every runtime behavior receives a focused RED→GREEN cycle. PR 4 runs the full
static gate, portable shell suite, model-free suite with 100% coverage,
`ds4-check` for common/every model prefix, and native build checks through the
compatible ds4-py checkout. Run dense qwen35, DFlash, Bonsai, CUDA, Metal, and
Qwen4 live gates only when their recorded models and hardware are available;
otherwise each is explicitly `not run` with the missing input.

The migration report separates patch reconstruction, build, real generation,
actual multi-token MTP evidence, performance, and model quality. Deferred
optimizations remain visible with their required measurements. Delivery uses
logical commits, the repository review loop, `gh stack submit --open`, and PR
descriptions linking the companion dependencies.
