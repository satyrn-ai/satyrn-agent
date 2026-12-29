# Satyrn experimental Pax UI design

Date: 2026-12-18
Issue: #60
Upstream contract: pydantic/pydantic-ai#18627
Implementation: rochecompaan/ds4-py#58, rochecompaan/ds4-py#69, and pydantic/pydantic-ai#18635
Status: Implemented; portable verification and live Bonsai 100K/Qwen 16K Pax PTY acceptance passed

## Intent

Add opt-in `satyrn-agent --ui pax` support without changing the default stock
frontend or moving Satyrn policy into ds4-py. Pax must open the same configured
Satyrn engine, expose the existing runtime controls, and preserve their identity
semantics.

## Current contract

Ds4-py `fb813a8eef1d5f2c444bedc84b5bc289e81eb7be` accepts an importable
`AgentExtension` for Pax. This merged main commit includes the Pax lifecycle
runtime and cooperative speculative hooks. The parent passes the extension class and original
argument list to the child. The child constructs the extension without
arguments, resolves its project and CLI configuration, and calls the existing
`open_session()`, `before_identity_change()`, and `after_identity_change()`
hooks. An extension may additionally implement `configure_pax()` and return
`PaxContributions` containing Pax commands and status callables.

Satyrn already implements every required runtime hook except `configure_pax()`.
Its `RuntimeController` owns DFlash, built-in MTP, think-budget controls,
acceptance metrics, status text, and identity reset/retention behavior.

## Approach

Pin ds4-py to the reviewed extension-aware revision and pin
`pydantic-ai-slim` directly to upstream PR head
`rochecompaan/pydantic-ai@396e93f27c3c4e44513f2471cc90ba0fd5d57348`.
Ds4-py's `agent` extra resolves Harness and Pax from that same commit, keeping
all three packages coherent at their 0.82.1 development versions. Satyrn needs
no uv source override. Release cleanup is tracked by
[ds4-py#70](https://github.com/rochecompaan/ds4-py/issues/70). Satyrn does not
add separate Pax entry points or launchers.

Add a focused `satyrn_agent.pax` adapter. `SatyrnAgentExtension.configure_pax()`
delegates to it after the normal `open_session()` path has created the wrapper.
The adapter returns:

- `/dflash`, forwarding argument strings to `RuntimeController.set_dflash()`;
- `/mtp`, forwarding to `RuntimeController.set_mtp()`;
- `/think-budget`, forwarding to `RuntimeController.set_think_budget()`; and
- status callables reading `status_text()` and `mtp_status_text()`.

The adapter does not parse policy values, duplicate validation, own mutable
state, or subscribe to stock footer events. Pax command handlers are idle-only
by default, preserving the controller's active-round guard. `CommandError` is a
`ValueError`, so existing usage errors remain user-correctable Pax errors.

Expose the controller's existing MTP visibility decision through a read-only
property. The MTP status callable returns an empty string while that decision
hides MTP; Pax filters empty status segments. This preserves the stock rule for
Qwen automatic/off operation while showing Bonsai or explicitly selected/active
MTP status.

## Lifecycle evidence

Do not add another identity lifecycle. [Upstream
pydantic-ai#18635](https://github.com/pydantic/pydantic-ai/pull/18635) publishes
`ConversationChanged.reason` and `fork_kind`, so ds4-py routes title, new,
resume, and fork events without inferring the operation from history. Title
publication only adopts host metadata. Empty and full forks retain native
transcript, controller, and acceptance state; truncated forks reset decode
history at the retained prefix; new and resume restore configured state.

Satyrn's direct adoption regressions pass the explicit title/full-fork reasons.
The real interactive child drives the contributed DFlash, MTP, and think-budget
commands, then exercises first-title publication, empty/full/truncated forks,
clear, and resume. It proves that title and forks retain all controls and
metrics, clear/resume restore configured state, and the startup identity hook
remains singular.

## Alternatives

### Downstream-owned plugin or launcher, rejected

This would duplicate ds4-py's process handoff, conversation adoption, persistence,
and cleanup. The merged extension contract exists to avoid that fork.

### Add Pax rendering to `RuntimeController`, rejected

The controller already owns native policy and stock status events. Keeping Pax
command construction in a small adapter avoids growing that 453-line module with
a second UI contract. The only controller addition is the public visibility
query needed by both UI semantics.

### Always display MTP, rejected

An unconditional MTP segment would make inactive Qwen sessions noisier than the
stock UI. A dynamic empty segment preserves existing visibility without
rebuilding contributions after each policy change.

## Test and delivery scope

Use model-free fake-native tests for controller commands, dynamic status, and a
real Pax child launched through `agent_cli.main()`. The child test uses test-only
`sitecustomize` injection for native behavior and observes the real plugin command
registration. It proves project/CLI precedence and startup settings across the
subprocess boundary. Do not add tests that only assert dependency versions or
README text; verify those with resolution, import, help, and documentation review.

Update the README with interactive and headless invocation, isolated state,
`DS4_PAX_HOME`, fresh history and `/resume`, and inherited unsupported options.
Run focused tests, the complete model-free coverage suite, shell regression
suite, and full static gate. Live native inference remains separate evidence.
