# AGENTS Evals Alignment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Align `AGENTS.md` with the record index and operating policies of `satyrn-evals` while preserving the engineering rules of `satyrn-agent`.

**Architecture:** Keep `AGENTS.md` as the agent entry point and add links to existing project records. Add the Testing Value Gate as a project-local skill. Add the generic SDD workflow, but leave out documentation-site rules and eval-specific evidence rules.

**Tech Stack:** Markdown, Git, devenv, uv, prek

**Spec:** [GitHub issue #121](https://github.com/satyrn-ai/satyrn-agent/issues/121)

**Scope revision:** The author approved the generic SDD workflow for PR #126 after the first review round.

- Status: closed

## Global Constraints

- Preserve the CUDA setup, quality gates, typing rules, shell rules, test rules, schema rules, live-parity warnings, and pull request review policy.
- Do not copy the Zensical documentation-site section.
- Include the generic SDD workflow in `docs/sdd.md`.
- Leave out eval-specific research, dataset, preregistration, and run-artifact rules.
- Use direct verification instead of new automated tests for this documentation change.
- Use Strict mode for the `simple-english` skill for new and edited documentation.

## Review Focus

- Every new local link must name an existing record.
- The model policy must retain the direct-agent and subagent restrictions from ADR 0002.
- The Testing Value Gate must not weaken the failing-test rule for runtime behavior changes.
- The new sections must not duplicate or replace existing engineering rules.
- The issue-creation rule must retain the exception for an explicit user request.
- The SDD rules must use `satyrn-agent` records and omit eval-specific evidence rules.

---

### Task 1: Add the record index and operating policies

**Files:**
- Modify: `AGENTS.md`
- Create: `.agents/skills/testing-value-gate/SKILL.md`

**Interfaces:**
- Consumes: Existing project records and ADR 0002.
- Produces: A project-local Testing Value Gate and links that agents can use from `AGENTS.md`.

- [ ] **Step 1: Add the Testing Value Gate**

Copy the gate from `satyrn-evals`. Preserve its questions, direct-verification exclusions, and requirement to state the direct check used.

- [ ] **Step 2: Add Project records and Operating rules**

Replace the Repository section with Project records. Link the README, contribution guide, glossary, ADRs, development guide, specs, and plans. Add operating rules for Superpowers, the pull request review loop, ADR 0002, the Testing Value Gate, and user-requested GitHub issues.

- [ ] **Step 3: Verify the new link targets**

Run:

```bash
for path in README.md CONTRIBUTING.md GLOSSARY.md docs/adr docs/development.md docs/specs docs/plans docs/adr/0002-frontier-model-consultation.md .agents/skills/testing-value-gate/SKILL.md; do
  test -e "$path" || { printf 'Missing: %s\n' "$path" >&2; exit 1; }
done
```

Expected: exit status 0 with no missing paths.

### Task 2: Add the documentation language policy and verify the change

**Files:**
- Modify: `AGENTS.md`

**Interfaces:**
- Consumes: The upstream `simple-english` skill.
- Produces: A Strict-mode language policy for repository documents, GitHub issues, and pull requests.

- [ ] **Step 1: Add Documentation language**

Adapt the policy from `satyrn-evals`. Preserve the skill-installation consent rule, the protection for exact technical text, and the statement that no tool guarantees compliance or certification.

- [ ] **Step 2: Review the diff**

Run `git diff --check` and inspect `git diff -- AGENTS.md .agents/skills/testing-value-gate/SKILL.md docs/plans/archive/2027-01-02-agents-evals-alignment.md`.

Expected: no whitespace errors, no removed engineering rules, and no Zensical sections.

- [ ] **Step 3: Run the complete static gate**

Run:

```bash
devenv shell -- uv run --frozen prek run --all-files --show-diff-on-failure
```

Expected: every hook passes.

- [ ] **Step 4: Commit**

```bash
git add AGENTS.md .agents/skills/testing-value-gate/SKILL.md docs/plans/archive/2027-01-02-agents-evals-alignment.md
git commit -m "docs: align agent guidance with satyrn-evals"
```

### Task 3: Add the generic SDD workflow

**Files:**
- Create: `docs/sdd.md`
- Modify: `AGENTS.md`
- Modify: `docs/plans/archive/2027-01-02-agents-evals-alignment.md`

**Interfaces:**
- Consumes: The generic SDD rules from `satyrn-evals` and the existing `satyrn-agent` records.
- Produces: One canonical feature-cycle workflow linked from the agent instruction index.

- [ ] **Step 1: Add `docs/sdd.md`**

Adapt the record, feature-cycle, glossary, archive, closure, and retrospective rules from `satyrn-evals`. Use `satyrn-agent` URLs and paths. Omit the Research and eval evidence section.

- [ ] **Step 2: Link the SDD rules from `AGENTS.md`**

Identify `AGENTS.md` as the agent instruction index. Add SDD rules to Project records. Make the Operating rules point to the SDD workflow with Superpowers.

- [ ] **Step 3: Verify the SDD record links**

Run:

```bash
for path in docs/sdd.md GLOSSARY.md docs/adr docs/specs docs/plans docs/reports .agents/skills/testing-value-gate/SKILL.md; do
  test -e "$path" || { printf 'Missing: %s\n' "$path" >&2; exit 1; }
done
```

Expected: exit status 0 with no missing paths.

- [ ] **Step 4: Run the complete static gate and commit**

Run `devenv shell -- uv run --frozen prek run --all-files --show-diff-on-failure`. Then commit the SDD workflow and its links with the subject `docs: add spec-driven development workflow`.

## Result

Added the project record index, operating rules, Testing Value Gate, Strict
documentation language policy, and generic SDD workflow. Preserved the existing
engineering rules and omitted eval-specific evidence and Zensical rules.

The static gate and local link checks passed. The initial implementation also
passed 53 shell tests and 548 Python tests with 100% coverage. The PR review
loop recorded the final record-closure corrections as R2-1, R2-2, and R2-3.
