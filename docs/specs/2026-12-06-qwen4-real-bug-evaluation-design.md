# Qwen4 real OSS bug-fix evaluation design

## Intent

Measure a real LiteLLM coding-agent repair rather than line identification or a
calculator smoke task. Use the confirmed Bedrock event-loop blocking bug from
`heki-oss-bench/bugs.tsv`, with a dynamic verifier and explicit harness-error
classification. Existing benchmark records remain unchanged.

## Scope and constraints

- Source snapshot: `/Volumes/WD_Black_SN8100/work/heki-oss-bench/src/litellm` at
  `48ebe308bcca39ccdd45fb37488a60ba668106c9`; never edit that checkout.
- Target: `BedrockFilesHandler.afile_content` in
  `litellm/llms/bedrock/files/handler.py`.
- Models: stock Qwen4-35B-A3B Q4_K_M and Qwen3.8-27B Q4_K_M on M4 Max.
- Use the canonical devenv + uv Python environment and `sys.executable`; install
  no dependencies and never use system Python or `-S` isolation.
- One fresh project per model, DFlash off, one model process at a time, and an
  `lsof` GGUF/libds4 preflight before every build/model run.
- Use the existing current `lib-satyrn/libds4.dylib` build.

## Approaches

1. **Load the real handler with stubbed external modules (selected).** Register
   minimal `litellm`, boto3, and botocore module boundaries, import the edited
   file as `litellm.llms.bedrock.files.handler`, and subclass only its existing
   AWS/URI helper methods. Correct helper-method and module-level refactors remain
   testable.
2. AST extraction of only `afile_content`. Rejected because valid helper-method
   or module-level repairs would fail for missing names.
3. Full LiteLLM environment. Rejected because the current locked environment
   lacks OpenAI and a second environment is prohibited.
4. Static search for `asyncio.to_thread`. Rejected as the sole oracle because it
   proves neither behavior nor loop responsiveness.

## Agent task

The prompt states that the async method constructs a synchronous boto3 S3 client,
calls `get_object`, and reads the body on the event-loop thread. Ask for the
smallest repair that preserves S3 arguments, returned bytes, response
construction, and exception scope. Do not prescribe a particular offload helper
or reveal the verifier/oracle. The prompt and exact flags are saved as evidence.

Both models receive `--temp 0 --top-k 0 --top-p 1 --min-p 0 --seed 1`,
`--think low`, `--tokens 2048`, `--request-limit 16`, and the same timeout.
Budget exhaustion is recorded as a model outcome, not silently rerun. Only a
harness/infrastructure error may receive one diagnostic rerun after its cause is
fixed.

## Verifier contract

The verifier loads the real edited module and checks all of the following:

- S3 arguments, credential fields, region, and SSL flag use distinct sentinels;
- `get_object` and `Body.read` run off the event-loop thread;
- a threadsafe loop handshake completes before each blocking fake call returns.
  This rejects `join()`/`result()` repairs that still stall the loop;
- the fake payload reaches the response unchanged;
- the result uses `HttpxBinaryResponseContent`, with status 200, the expected
  content type, and the expected request method/URL;
- a `get_object` exception becomes `ValueError` containing the S3 URI;
- a `boto3.client` exception retains its original exception type because client
  construction is outside the original try block.

Use a per-check JSON report and these exit classes:

- 0: every behavioral contract passes;
- 1: a behavioral contract fails, with the failed checks named;
- 2: harness, import, unsupported-module, or verifier error; never counted as a
  model failure.

The current source must fail the loop/thread contract. Before model trials, an
oracle matrix must pass with:

- an inline `asyncio.to_thread` repair;
- a helper-method repair;
- an `anyio.to_thread.run_sync` repair.

At least two incorrect mutants must fail: one that offloads only `Body.read`, and
one that widens the try block to include client construction.

## Agent visibility and audit

The local shell is not a security boundary. Do not claim otherwise. The verifier
and oracle are removed from the active comparison directory during each agent
run and materialized only afterward. This reduces accidental discovery but does
not prevent deliberate access.

After every run, scan the runtime's `events.jsonl` and tool logs for references to
the comparison directory, hidden/oracle names, or absolute paths outside the
project. Record the audit. Any such access voids the run for benchmark use.

## Source integrity and evidence

Record the original handler SHA-256 and require each project copy to match before
the run. Afterward, preserve the final handler content/digest and diff, and record
that `git status --porcelain` in the read-only LiteLLM snapshot remains empty.
Keep agent logs, tool calls, elapsed time, verifier JSON, and audit results.

One run per model is a difficult-task diagnostic, not a general coding
leaderboard or robust timing claim. Add the result to the existing PR coding
comparison without overwriting prior records. The A2A DNS bug remains a separate
unexecuted task. The PR remains unmerged; its ready/draft state belongs to the
owner.
