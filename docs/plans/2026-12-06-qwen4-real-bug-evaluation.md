# Qwen4 Real OSS Bug Evaluation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure a real LiteLLM event-loop bug repair with a dynamic verifier, valid refactors, explicit error classes, and a post-run visibility audit.

**Architecture:** Import the edited handler with minimal external-module stubs, preserving valid helper/module refactors. Fake S3 operations check both thread identity and a threadsafe event-loop handshake. A separate oracle matrix and incorrect mutants validate the verifier before model trials. The agent runner reuses the existing live-task scaffolding and runs the hidden verifier externally.

**Tech Stack:** Python standard library, existing Satyrn Agent/AgentRuntime, ds4-py, anyio/httpx already in the locked environment, stock GGUF models, devenv + uv.

**Spec:** `docs/specs/2026-12-06-qwen4-real-bug-evaluation-design.md`

## Global Constraints

- `E=/Users/koudai/work/satyrn-handoff/evidence/qwen4-35b`; new evidence goes to `$E/real-bug-comparison`. Do not modify the LiteLLM checkout or prior records.
- Use `sys.executable` or `devenv shell -- uv run --frozen python`; install nothing and never use system Python or `-S` isolation.
- Before every build/model run require empty `lsof | grep -E '\.gguf|libds4'`; run one model process with `timeout -k 10`.
- Verifier exit 0 is pass, 1 is behavioral failure, and 2 is harness/import/unsupported error. Class 2 is never a model failure.
- Hidden artifacts are absent from the active comparison directory during model runs. The shell is not a sandbox; audit every run and void it on hidden/oracle/outside-project references.
- Both models receive identical seed, sampling, `--think low`, `--tokens 2048`, `--request-limit 16`, DFlash off, and timeout. Budget exhaustion is a model outcome; only a fixed infrastructure error may receive one diagnostic rerun.
- Keep PR #50 unmerged and preserve its owner-controlled ready/draft state.

## Review Focus

- A helper-method repair can fail an extractor: Task 1 imports the complete edited handler and tests a helper-method oracle.
- Thread identity alone accepts `join()`: Task 1 requires the loop handshake to complete before fake blocking calls return.
- Agent shell access can leak hidden material: Task 2 removes it during the run and audits raw runtime events afterward.
- Exception scope can widen silently: Task 1 requires client-construction errors to retain their original type.
- Infra failure can be mislabeled as model failure: every verifier result has per-check JSON and exit class 2 for harness errors.

---

### Task 1: Dynamic verifier and oracle qualification

**Files:**
- Create: `$E/real-bug-comparison/bedrock_hidden_test.py`
- Create: `$E/real-bug-comparison/validate_oracle.py`
- Create: `$E/real-bug-comparison/RESULTS.md`

**Interfaces:**
- Produces: `bedrock_hidden_test.py HANDLER --json RESULT`, with exit 0 pass, 1 behavioral failure, and 2 harness error.

- [ ] **Step 1: Implement real-module loading and fake boundaries**

Register the minimum litellm/boto3/botocore modules and load the edited file under its real module name. Subclass only existing AWS/URI helpers. Use unique sentinels for URI, bucket, key, credentials, region, and SSL. Preserve all current/oracle source files outside agent projects.

- [ ] **Step 2: Implement behavioral checks and error classes**

Check call arguments/counts, off-loop thread IDs, and a `call_soon_threadsafe` handshake before fake calls return. Check returned wrapper type, bytes, status, headers, request method/URL, get_object-to-ValueError mapping, and unchanged client-construction exception type. Emit per-check JSON; return 2 on import/harness errors.

- [ ] **Step 3: Prove current-source RED**

Run with `sys.executable`. Expected: class 1 naming the loop/thread or handshake checks, not an import error. Preserve the report and command.

- [ ] **Step 4: Qualify independent correct and incorrect variants**

Require GREEN for inline `asyncio.to_thread`, helper-method, and `anyio.to_thread.run_sync` repairs. Require class 1 for a mutant that offloads only `Body.read` and a mutant that wraps client construction in the try block. If any oracle fails, fix the verifier/oracle before model execution.

- [ ] **Step 5: Record the qualification gate**

Write the source revision/hash, current failure, correct-oracle passes, incorrect-mutant failures, commands, and limitations in RESULTS.md. No model trial precedes this record.

### Task 2: Agent runs, visibility audit, and PR comparison

**Files:**
- Modify: `$E/coding-comparison/live_coding_task.py`
- Create: `$E/real-bug-comparison/prompt.txt`
- Modify: `$E/real-bug-comparison/RESULTS.md`
- Modify: `$E/coding-comparison/pr-comment.md`
- Modify: draft PR #50 comparison comment

**Interfaces:**
- Consumes: Task 1 verifier and existing current `lib-satyrn/libds4.dylib` build.
- Produces: one externally verified Bedrock repair per model, with raw evidence and audit.

- [ ] **Step 1: Parameterize the existing live runner**

Extend the existing runner with a task fixture and external verifier command rather than duplicating its runtime scaffolding. Record the prompt and identical flags. Require each fresh handler copy to match the original SHA-256 before execution.

- [ ] **Step 2: Run Qwen4 and Qwen3.8 sequentially**

Use separate projects/logs/results, DFlash off, and lsof preflights. Preserve wrong repairs as model failures. Investigate ABI/harness failures before counting them; allow at most one diagnostic rerun after a fixed class-2 error. Record budget exhaustion explicitly.

- [ ] **Step 3: Audit visibility and source integrity**

Remove hidden/oracle artifacts during each model run and restore them for the post-run verifier. Scan `events.jsonl` and tool logs for comparison-directory, hidden/oracle, or outside-project path references. Void a run on any such access. Preserve final content/digest/diff and prove the original LiteLLM checkout remains unchanged.

- [ ] **Step 4: Publish the evidence**

Update RESULTS.md and the existing PR coding-comparison comment with the Bedrock result, tool calls, verifier checks, audit, and elapsed time. State that this is one real OSS bug-fix diagnostic and that A2A was not run. Do not overwrite previous records or merge the PR.
