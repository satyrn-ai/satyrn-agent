---
name: testing-value-gate
description: Use when deciding whether to add an automated test, reviewing test value, or choosing direct verification for static records.
---

# Testing Value Gate

Use automated tests by default for production behavior changes, bug fixes,
reusable logic, parsing and validation, API contracts, error handling,
security-sensitive behavior, and regressions.

## Gate questions

Before you write a new test, apply these questions:

- Will this test prove behavior rather than restate implementation or
  configuration?
- Can it fail for a meaningful regression?
- Will future maintainers benefit when they do this test again?
- Is the behavior reusable or risky enough to justify test maintenance?

If the answer is no, do not write a new automated test. Use direct
verification instead.

## Direct verification

Do not write new tests only to assert:

- GitHub Actions workflow YAML content
- Dependency or requirements versions
- Package lock contents
- Static configuration values
- Documentation text
- One-off script structure

For those cases, use the applicable command instead, such as linting, syntax
checks, dry runs, builds, or existing test suites.

When you skip a new test, state the direct check that you used instead.
