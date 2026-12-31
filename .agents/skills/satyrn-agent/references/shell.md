# satyrn-agent: shell policy

ShellCheck covers tools and shell tests through prek, with `--external-sources`.

## Directives

- A dynamic `source` command needs a repository-relative `shellcheck source=...`
  directive when ShellCheck cannot resolve the path itself.
- A sourced Bash library without a shebang needs an explicit
  `shellcheck shell=bash` directive.
- Quote intentional literal constructs, or add a narrowly scoped directive with a
  reason.
- Do not disable source following or warning categories globally.

## After a ShellCheck-driven edit

Run the shell suite. Static analysis does not replace behavioural tests:

```bash
bash tests/ds4_tools_test.sh
```

Run the focused shell module for the subsystem you changed first, then the full
gate. For workflow changes also run:

```bash
actionlint .github/workflows/ci.yml .github/workflows/ds4-tools.yml
```
