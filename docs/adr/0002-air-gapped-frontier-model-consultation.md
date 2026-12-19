---
status: proposed
---

# Allow air-gapped frontier-model consultation

Satyrn Agent uses open-weight models for production inference and for
model-assisted development and review, as
[ADR 0001](0001-use-open-weight-models.md) requires. This ADR is standalone and
suggestive. ADR 0001 remains accepted and controlling.

A human developer or reviewer can consult a frontier-lab model as a last
resort. The human must discuss the idea with an open-weight model first.
Coding agents must not consult a frontier-lab model, directly or through
subagents.

Frontier output can inform ideas, spotted flaws, and design direction. Do not
copy text, code, patches, tests, review findings, or wording. Do not commit,
post, or rely on frontier output directly.

When a human consults a frontier-lab model, the human writes the conclusions
in a Markdown file. The file names the model and provider. Include the file in
the pull request review evidence for full disclosure.

After the consultation, the human starts a new session with an open-weight
model. The human uses Superpowers brainstorming with the Markdown file as
input. A human or an open-weight model must derive each finding again and make
sure that it is sound before a commit or post.

## Context and rationale

ADR 0001 bans frontier-lab models from production inference and from
model-assisted development and review. That ban addresses terms-of-service
risk and the risk of output use or competing-model training.

A human can still explore a large idea with a frontier-lab model before work
starts. This practice is useful when a problem is large or when a second
opinion exposes a flaw or a better design direction. The air gap keeps
frontier output out of the repository and the review record. Disclosure makes
the practice visible in the PR review evidence.

This practice has an inbound concern only. Frontier output must not enter the
Satyrn repository, the review record, or the model-training workflow. Sending
Satyrn material to a frontier provider for consultation is not the concern of
this ADR.

Starting with an open-weight model shows that the project derived the big idea
before it consulted a frontier lab. This order protects against a claim that
the frontier model supplied the design.

The current review providers are DeepSeek and Kimi. A change to a review
provider or model requires the license and terms review that ADR 0001
requires.

## Options considered

- Strict ban (ADR 0001). No frontier consultation in any form.
- Air-gapped consultation without disclosure. Easy to follow, but uncheckable
  and leaves no record.
- Air-gapped consultation with disclosure (chosen). Keeps frontier output out
  of the project and records each consultation.
- Terms-compliance policy with disclosure and no provider ban. Requires
  provider-by-provider terms review and weakens the open-weight policy.
- Default ban with recorded exceptions. Keeps a clean default, but turns the
  practice into a recurring judgment call.

## Consequences

- ADR 0001 remains accepted and controlling.
- A human can consult a frontier-lab model only as a last resort, after an
  open-weight model review.
- Coding agents must not consult frontier-lab models, directly or through
  subagents.
- No frontier text, code, patches, tests, review findings, or wording enters
  the repository or the review record.
- The human discloses each consultation in a Markdown file in the PR review
  evidence. The file names the model and provider.
- The human restarts in an open-weight model and uses Superpowers brainstorming
  with that file. A human or an open-weight model derives each finding again
  before a commit or post.
