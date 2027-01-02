# AGENTS Evals Alignment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Align `AGENTS.md` with the record index and operating policies of `satyrn-evals` while preserving the engineering rules of `satyrn-agent`.

**Architecture:** Keep `AGENTS.md` as the agent entry point and add links to existing project records. Add the Testing Value Gate as a project-local skill. Do not add the SDD workflow or documentation-site rules in this change.

**Tech Stack:** Markdown, Git, devenv, uv, prek

**Spec:** [GitHub issue #121](https://github.com/satyrn-ai/satyrn-agent/issues/121)

## Global Constraints

- Preserve the CUDA setup, quality gates, typing rules, shell rules, test rules, schema rules, live-parity warnings, and pull request review policy.
- Do not copy the Zensical documentation-site section.
- Do not add `docs/sdd.md` in this change.
- Use direct verification instead of new automated tests for this documentation change.
- Use Strict mode for the `simple-english` skill for new and edited documentation.

## Review Focus

- Every new local link must name an existing record.
- The model policy must retain the direct-agent and subagent restrictions from ADR 0002.
- The Testing Value Gate must not weaken the failing-test rule for runtime behavior changes.
- The new sections must not duplicate or replace existing engineering rules.
- The issue-creation rule must retain the exception for an explicit user request.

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

Run `git diff --check` and inspect `git diff -- AGENTS.md .agents/skills/testing-value-gate/SKILL.md docs/plans/2027-01-02-agents-evals-alignment.md`.

Expected: no whitespace errors, no removed engineering rules, and no SDD or Zensical sections.

- [ ] **Step 3: Run the complete static gate**

Run:

```bash
devenv shell -- uv run --frozen prek run --all-files --show-diff-on-failure
```

Expected: every hook passes.

- [ ] **Step 4: Commit**

```bash
git add AGENTS.md .agents/skills/testing-value-gate/SKILL.md docs/plans/2027-01-02-agents-evals-alignment.md
git commit -m "docs: align agent guidance with satyrn-evals"
```
