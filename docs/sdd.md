# Spec-driven development

This file defines how Satyrn Agent plans, tracks, documents, and reviews work.
If this file disagrees with a spec or plan, this file governs.
Use the [glossary](../GLOSSARY.md) for project-specific or potentially ambiguous
terms. Obey the [documentation language rules](../AGENTS.md#documentation-language)
for every project document.

## Records and tracking

Each record has one purpose:

| Record | Purpose |
| --- | --- |
| [GitHub Milestones](https://github.com/satyrn-ai/satyrn-agent/milestones) | Roadmap of undated groups of related feature cycles and closed milestone archive |
| [GitHub Issues](https://github.com/satyrn-ai/satyrn-agent/issues) | Individual feature cycles, discussions, problem reports, or unscheduled ideas |
| GitHub pull request | Implementation and review for one feature cycle |
| `docs/specs/` | Designs for product behavior and public contracts |
| `docs/plans/` | Implementation plans for work that needs them |
| `docs/reports/` | Validation reports and durable investigation results |
| [Architecture decision records](adr/) | Durable cross-cycle decisions |
| [Glossary](../GLOSSARY.md) | Project-specific or potentially ambiguous terms |

Link each feature-cycle pull request to its GitHub issue with `Closes #N`.
Link supporting specs, plans, reports, and ADRs from the issue or pull
request.

## Roadmap and feature cycles

The [GitHub Milestones page](https://github.com/satyrn-ai/satyrn-agent/milestones)
is the project roadmap. A GitHub milestone is an undated group of related
feature cycles that share a goal or common brainstorming. Do not treat a
milestone as a schedule or add a due date unless a release needs one.

A feature cycle is one GitHub issue that delivers one bounded result. The
result can be a product change, research verdict, infrastructure change, or
housekeeping outcome. One cycle must fit one reviewable pull request.

Standalone GitHub issues without a milestone are permitted for unscheduled
ideas or one-off work that does not need a group.

Use native GitHub state instead of custom status labels:

- An open issue without a linked pull request is proposed work.
- An open issue with a linked pull request is work in flight.
- Merging a pull request with `Closes #N` closes the issue and the cycle.
- Close a GitHub milestone when all its issues close.

Do not duplicate GitHub issue or milestone state in repository files.

## Feature-cycle workflow

Every feature cycle uses the
[Superpowers](https://github.com/obra/superpowers) brainstorm, spec, plan, and
implement workflow:

1. Brainstorm at a level that matches the work. Retrieve existing decisions
   and evidence. Get human approval before implementation.
2. Write a spec when product behavior or a public contract changes. Put it in
   `docs/specs/YYYY-MM-DD-<topic>-design.md`. Write a short "User-facing
   behavior" section in the spec. List the commands, options, output, and
   errors that the user will see, or write `none`. Write an ADR for a durable
   decision that affects several cycles. Put it in
   `docs/adr/NNNN-short-title.md`. Do not create an ADR for a correction to a
   proposal that is under review.
3. Write a plan when the work has dependent steps, substantial risk, external
   effects, or an uncertain implementation path. Put it in
   `docs/plans/YYYY-MM-DD-<topic>.md`. The plan includes tasks to write or
   update the applicable project documents.
4. Implement one bounded cycle, apply the
   [Testing Value Gate](../.agents/skills/testing-value-gate/SKILL.md), and
   update its documentation.
5. Review the result and evidence before cycle closure. Make sure that the
   project documents match what the cycle built. Before human review, use the
   [PR review loop](https://github.com/rochecompaan/patchmill/tree/main/skills/pr-review-loop).
   Use it again after pushing changes to a reviewed pull request. Record every
   finding and its outcome in the pull request description.

Small housekeeping work needs no spec or plan. It still needs proportionate
brainstorming, human approval before implementation, and review. The GitHub
issue and pull request can carry its record.

## Glossary maintenance

Keep [the glossary](../GLOSSARY.md) as the single reader-facing glossary for
project-specific or potentially ambiguous terms. Keep each definition to one
or two sentences. Link other glossary terms inside a definition, and list
forbidden aliases when that prevents confusion. Surface conflicts with
existing definitions, compare terms against current code and records, and
update the glossary as soon as a term is resolved. Do not put specs, plans, or
implementation details in the glossary.

## Archive behavior

Closed GitHub milestones and closed GitHub issues form the roadmap archive.

Give each plan a `- Status: active` line at creation. Keep the plan in
`docs/plans/` during implementation. When implementation is completed for the
cycle pull request, change the plan status to `closed` or `superseded`. Add a
short `## Result` section and move the plan to `docs/plans/archive/`. If review
changes the cycle before merge, update the `## Result` section in place
instead of appending a commit log. Keep reports and ADRs in their normal
locations.

Update every link that points to a moved file. Make sure that the relative
links inside it still resolve.

## Close a feature cycle

At branch completion, use the Superpowers `finishing-a-development-branch`
skill. Link the cycle pull request to its GitHub issue with `Closes #N` so
merge closes the cycle automatically.

Before you merge the pull request:

1. Include `Closes #N` and links to supporting evidence in the pull request
   description.
2. Update the documentation and glossary terms introduced by the cycle.
3. Write or update the plan `## Result` and move the completed plan to
   `docs/plans/archive/` when a plan exists.
4. Make sure that every claim has supporting evidence.
5. Apply the [Testing Value Gate](../.agents/skills/testing-value-gate/SKILL.md)
   and do the project checks that apply to the change.

Close the GitHub milestone when all its issues close. Cycle closure does not
publish a package or prove release readiness. A release cycle must define and
finish its own publication checks.

## Process retrospective

Hold a process retrospective after the first three closed cycles. Review
milestone accuracy, cycle size, document usefulness, evidence links, and
process overhead. Record decisions and adjust the process through a reviewed
change.
