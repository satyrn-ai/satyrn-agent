# satyrn-agent: review before a pull request

Agent correctness review happens on the author's side, before a person reviews the
pull request.

## The author's loop

1. Check whether the `pr-review-loop` skill is available. If it is not, install it
   from its upstream source into your agent's user-level skill directory, never
   into this repository.
2. Confirm the reviewer models to use from the developer's current setup. They must
   obey ADR 0002: open-weight models for model-assisted review.
3. Run the loop before you request human review, and again after you push code
   changes, including changes made in answer to a human reviewer.
4. Use a fresh reviewer for each round. Alternating between two models is
   recommended when your setup supports it, and it is not required.

## What the pull request carries

- A "Review evidence" section with an "Evidence head" commit that matches the pull
  request head. Human reviewers check that they match.
- The visible summary: the items to check, the fixes made, and the findings you
  declined or deferred.
- For a frontier consultation, the disclosed Markdown file named by ADR 0002, with
  the frontier model and provider, the open-weight model and provider used in the
  prior review, and the date.

Human reviewers read that summary, then look at what smells off, maintainability
and fit with the spec. Human reviewers should not run agents for correctness
reviews or post agent-written reviews; the author's loop already covers
correctness. A reviewer who doubts the evidence asks the author to run another
loop.

## Commit and body style

Conventional subjects in lower case: `feat:`, `fix:`, `docs:`, `test:`, `chore:`
or `ci:`. The body says what was wrong and why this fixes it. Keep behavioural and
formatting changes in separate commits. Documentation language follows the
project's rules for that repository; satyrn-evals requires ASD-STE100 Strict mode
in its own documents, issues and pull requests.
