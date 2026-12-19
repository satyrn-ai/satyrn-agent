---
status: accepted
date: 2026-12-19
deciders: Project owner, with frontier-consultation scope approved in PR #76
---

# Allow frontier-model consultation

Satyrn Agent uses open-weight models for production inference and for
model-assisted development and review. This ADR supersedes
[ADR 0001](0001-use-open-weight-models.md).

Frontier-lab models come from OpenAI, Anthropic, or Google Gemini. An
open-weight model has weights that anyone can download. Its current license and
service terms must permit Satyrn's intended harness development and
fine-tuning use.

Production inference and model-assisted development and review must use
open-weight models. Production configuration must not depend on OpenAI,
Anthropic, or Gemini models.

A human developer or reviewer can consult a frontier-lab model as a last
resort. The human must first get an open-weight model review. The human must
complete that review and work through its findings before the consultation.
Coding agent sessions that work directly with the repository must not consult a
frontier-lab model, directly or through subagents. This human consultation is
the only exception to the open-weight requirement.

Frontier output can point at ideas, suspected flaws, and design direction. Do
not copy the frontier model's review findings, analysis text, or wording. Do
not copy text, code, patches, or tests. Do not commit or post frontier output
directly, except the disclosed Markdown file described below. Do not rely on
frontier output directly.

When a human consults a frontier-lab model, the human or the model writes the
conclusions in a Markdown file. A human must review the file. The file names the
frontier model and provider, the open-weight model and provider used in the
prior review, and the date. Include the file in the pull request review
evidence for full disclosure.

The human decides how to bring the conclusions into the open-weight workflow.
The human can add the Markdown file as material in the current session or in a
new session. A human or an open-weight model must derive each finding again and
make sure that it is sound before a commit or post.

## Context and rationale

ADR 0001 banned frontier-lab models from production inference and from
model-assisted development and review. That ban addresses terms-of-service
risk and the risk of output use or competing-model training.

A human can still explore a large idea with a frontier-lab model before work
starts or during a session. This practice is useful when a problem is large or
when a second opinion exposes a flaw or a better design direction. The rules
below keep frontier output out of the repository and the review record, except
the disclosed Markdown file. Disclosure makes the practice visible in the PR
review evidence.

This practice has an inbound concern only. Frontier output must not enter the
Satyrn repository, the review record, or the model-training workflow. The one
exception is the disclosed Markdown file in the PR review evidence. Sending
Satyrn material to a frontier provider for consultation is not the concern of
this ADR.

The project first gets an open-weight model review. This order shows that the
project derived the big idea before it consulted a frontier lab. The order also
protects against a claim that the frontier model supplied the design.

The current review providers are DeepSeek and Kimi. A change to a review
provider or model requires the license and terms review that ADR 0001 requires.

Satyrn ADR numbering is independent of ds4-py ADR numbering. For example,
ds4-py ADR 0002 is its tool-approval policy.

## Options considered

Satyrn considered these options:

- Strict ban (ADR 0001): No frontier consultation in any form.
- Frontier consultation without disclosure: This option is easy to follow, but
  it is uncheckable and leaves no record.
- Frontier consultation with disclosure (chosen): This option keeps frontier
  output out of the project and records each consultation.
- Terms-compliance policy with disclosure and no provider ban: This option
  requires a terms review for each provider and weakens the open-weight policy.
- Default ban with recorded exceptions: This option keeps a clean default, but
  it turns the practice into a recurring judgment call.

## Consequences

This ADR has these consequences:

- ADR 0001 is superseded by this ADR.
- Production inference and model-assisted development and review must use
  open-weight models. Production configuration must not depend on OpenAI,
  Anthropic, or Gemini models.
- Self-hosted and hosted inference are allowed for an open-weight model. Its
  current license and service terms must permit Satyrn's intended harness
  development and fine-tuning use. Record that review with the model choice.
- A human can consult a frontier-lab model only as a last resort. The
  open-weight model review must be complete and the human must work through its
  findings first.
- Coding agent sessions that work directly with the repository must not consult
  frontier-lab models, directly or through subagents.
- No frontier text, code, patches, tests, review findings, or wording enters
  the repository or the review record, except the disclosed Markdown file.
- A human or the frontier model writes the Markdown file, and a human must
  review it. The file names the frontier model and provider, the open-weight
  model and provider, and the date. The human includes the file in the PR review
  evidence.
- The human brings the Markdown file into the open-weight workflow. A human or
  an open-weight model derives each finding again before a commit or post.
