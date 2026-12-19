---
status: superseded
date: 2026-11-30
deciders: Project owner, with production and development/review scope approved in PR #47
---

# Use open-weight models

Satyrn Agent develops a model harness and fine-tunes its own model. Production
inference and model-assisted development and review must use **open-weight
models** whose licenses permit those uses. We do not use frontier-lab models
from OpenAI, Anthropic, or Google Gemini because restrictions on output use or
competing-model training could conflict with this work, and Satyrn will not
accept that terms-of-service risk.

## Consequences

- Self-hosted and hosted inference are both allowed when the model is
  open-weight and its current license and service terms permit Satyrn's intended
  harness development and fine-tuning use. Record that review with the model
  choice; open weights alone do not prove that every use is permitted.
- Production configuration must not depend on OpenAI, Anthropic, or Gemini
  models. Development and review agents follow the same restriction to avoid
  introducing those providers into the project's model-training workflow.
- The current review providers are DeepSeek and Kimi. A provider or model change
  requires the same license and terms review; changing this policy requires an
  ADR that supersedes this one.

## Superseded by

[ADR 0002: Allow air-gapped frontier-model consultation](0002-air-gapped-frontier-model-consultation.md)
