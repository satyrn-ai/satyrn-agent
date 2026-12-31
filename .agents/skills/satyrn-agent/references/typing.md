# satyrn-agent: typing, lint and suppression policy

The gate bans `TypeGuard`. It runs `ty` and Ruff with no per-file ignores.

## Narrowing and types

- Use `TypeIs`, never `TypeGuard`, for custom type-narrowing validators.
- Prefer precise domain types, `TypedDict`, `Protocol` and generics. Use `object`
  for unknown values that will be narrowed. Keep `Any` only at reviewed dynamic
  boundaries such as ctypes.
- Use standard-library `TypeIs`, `override`, `Required`, `NotRequired` and
  `ReadOnly`. Use `typing_extensions.TypedDict` when you need `closed` and
  `extra_items`.
- Use lowercase `typing_extensions.sentinel` and the sentinel object itself in
  unions. Do not use `Literal[sentinel]`.
- Use PEP 695 `type` aliases and generic syntax. Use `Never` only for
  non-returning or unreachable paths.
- Validate dynamic values at their boundary instead of casting them through
  ordinary modules.

## Suppressions

- Never use `--unsafe-fixes`, blanket suppression comments or broad per-file
  ignores to make a check pass.
- Every suppression is narrow, specific and justified by a real checker limitation
  or a project contract.
- Do not change public behaviour only to satisfy a linter.

## Configuration objects

Production external configuration reads `schemas/satyrn-config.schema.json`,
generated TypedDicts and `config_from_dict`. After a schema edit, regenerate both
named jobs. Do not use Pydantic BaseModel or TypeAdapter for it.
