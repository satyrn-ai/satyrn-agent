# Satyrn Startup Banner Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Show the approved dark/light Satyrn artwork in the PAX startup banner with correct width and color fallbacks.

**Architecture:** Package the two ANSI samples as immutable Python data and render them through Rich under PAX's branding and background scopes. A Satyrn PAX entrypoint installs the renderer; a narrow adapter reuses ds4-py's child launcher while replacing only its entrypoint module.

**Tech Stack:** Python 3.14, Rich, ds4-py's pinned PAX launcher, pytest, uv/devenv.

**Spec:** `docs/specs/2026-12-21-satyrn-startup-banner-design.md`

## Global Constraints

- Preserve the approved twelve-row, maximum-95-column artwork exactly; do not redesign it.
- Keep all artwork in the repository and add no runtime image or font dependencies.
- Use the plain `SATYRN` fallback below 95 columns; never wrap or crop the full artwork.
- Respect PAX background detection, Rich color settings, and `NO_COLOR`.
- Do not edit upstream ds4-py/PAX files or change unrelated startup and PAX behavior.
- Write each behavior test first and watch it fail for the intended reason before implementation.

## Review Focus

- Exactly 95 columns must select the full artwork, while 94 must fall back; test the boundary in Task 1.
- Light and dark samples must have identical visible geometry; test theme selection in Task 1.
- `NO_COLOR` must suppress ANSI escapes without dropping Unicode artwork; test the real environment variable in Task 1.
- Wider consoles must not wrap or add rows; test 120 and 160 columns in Task 1 and manually at all requested widths in Task 3.
- Launcher substitution must not leak its subprocess facade after an exception; test restoration in Task 2 and run real PAX child scenarios.

---

### Task 1: Banner artwork and renderer

**Files:**
- Create: `src/satyrn_agent/banner_art.py`
- Create: `src/satyrn_agent/banner.py`
- Test: `tests/e2e/model_free/test_banner.py`

**Interfaces:**
- Produces: `DARK_ARTWORK: tuple[str, ...]` and `LIGHT_ARTWORK: tuple[str, ...]`, each containing twelve ANSI strings.
- Produces: `print_banner(console: rich.console.Console) -> None`.

- [ ] **Step 1: Write failing renderer tests**

Add tests that create real Rich `Console` instances over `StringIO` and call
`print_banner`. Assert: 80 and 94 columns produce exactly `SATYRN\n`; 95 columns
produces twelve lines with a maximum visible width of 95 and contains Braille,
orbit, moon, and star glyphs; 120 and 160 columns produce the same twelve visible
lines as 95 without wrapping. Under `theme.use(..., background='#FFFFFF')`, the
visible lines match dark output but representative light RGB escapes replace dark
ones. With `NO_COLOR=1`, full artwork remains but the output contains no ESC byte.
Use a small independent ANSI-removal helper in the test, not artwork snapshots.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `devenv shell -- uv run --frozen pytest tests/e2e/model_free/test_banner.py -v`
Expected: collection fails because `satyrn_agent.banner` does not exist.

- [ ] **Step 3: Add the approved artwork and minimal renderer**

Generate `banner_art.py` once from the two approved `/tmp` samples during
implementation, escaping ANSI bytes as `\x1b` in Python literals and omitting only
leading/trailing blank lines. In `banner.py`, use a 95-column threshold,
`theme.light_background()`, `theme.branded()`, `Text.from_ansi`, and
`console.print(..., soft_wrap=True)`. Use `theme.LOGO` for the plain fallback.

- [ ] **Step 4: Run renderer tests to verify they pass**

Run: `devenv shell -- uv run --frozen pytest tests/e2e/model_free/test_banner.py -v`
Expected: all renderer tests pass with no warnings.

- [ ] **Step 5: Commit the renderer**

```bash
git add src/satyrn_agent/banner.py src/satyrn_agent/banner_art.py tests/e2e/model_free/test_banner.py
git commit -m "feat(pax): render approved Satyrn banner"
```

### Task 2: Satyrn PAX entrypoint and child launch integration

**Files:**
- Create: `src/satyrn_agent/pax_entrypoint.py`
- Create: `src/satyrn_agent/pax_launcher.py`
- Modify: `src/satyrn_agent/cli.py`
- Modify: `tests/e2e/model_free/test_banner.py`
- Modify: `tests/e2e/model_free/test_harness_pax.py`

**Interfaces:**
- Consumes: `print_banner(console: Console) -> None` from Task 1.
- Produces: `pax_launcher.run_pax(args: argparse.Namespace, *, extension: AgentExtension | None = None, argv: Sequence[str] = ()) -> int`.
- Produces: a `python -m satyrn_agent.pax_entrypoint` child that otherwise follows ds4-py's `run_pax` behavior.

- [ ] **Step 1: Write failing entrypoint, launcher, and routing tests**

Add a `runpy` test whose fake PAX main calls the real `welcome.print_banner` global;
running `satyrn_agent.pax_entrypoint` as `__main__` must print `SATYRN` at width 80
and restore the previous welcome function afterward in test cleanup. Add launcher
tests with controlled doubles at the ds4-py process boundary: the delegated command
must differ only in module name, environment and argv must pass through, the return
status must propagate, and the original subprocess reference must be restored after
both return and exception. Add a CLI routing test proving `--ui pax` uses the Satyrn
launcher and a missing-PAX test preserving ds4-py's public error. In
`_run_pax_child`, require `'\nSATYRN\n'` in real captured child output.

- [ ] **Step 2: Run the new tests to verify they fail**

Run: `devenv shell -- uv run --frozen pytest tests/e2e/model_free/test_banner.py tests/e2e/model_free/test_harness_pax.py::test_real_pax_child_composes_satyrn_and_registers_contributions -v`
Expected: entrypoint import fails and the real child assertion cannot find the Satyrn fallback.

- [ ] **Step 3: Implement the entrypoint and narrow launcher adapter**

In `pax_entrypoint.py`, follow ds4-py's hook pattern and then call PAX's normal
`__main__.main`. In `pax_launcher.py`, call the pinned upstream `run_pax` with a
temporary subprocess facade limited to `Popen` and `TimeoutExpired`; replace index
2 of the fixed child command with `satyrn_agent.pax_entrypoint` and restore the
original reference in `finally`. In `cli.py`, retain ds4-py's parser, stock command,
validation, and exceptions while routing only its PAX branch to this adapter.

- [ ] **Step 4: Run focused integration tests to verify they pass**

Run: `devenv shell -- uv run --frozen pytest tests/e2e/model_free/test_banner.py tests/e2e/model_free/test_harness_pax.py -v`
Expected: all banner and PAX tests pass, including real child composition and lifecycle scenarios.

- [ ] **Step 5: Commit the PAX integration**

```bash
git add src/satyrn_agent/cli.py src/satyrn_agent/pax_entrypoint.py src/satyrn_agent/pax_launcher.py tests/e2e/model_free/test_banner.py tests/e2e/model_free/test_harness_pax.py
git commit -m "feat(pax): launch Satyrn-branded entrypoint"
```

### Task 3: Visual review and full verification

**Files:**
- Modify only if verification exposes a defect: files from Tasks 1–2.
- Create outside the repository for review: `/tmp/satyrn-banner-rendered/`.

**Interfaces:**
- Consumes: the integrated `print_banner` and real Satyrn PAX entrypoint.

- [ ] **Step 1: Render and compare all requested modes**

Use the integrated renderer to create dark, light, and `NO_COLOR` outputs at 80,
95, 120, and 160 columns. Compare 95-column visible text and ANSI styling with the
approved samples, inspect wider output for unchanged geometry, and produce visual
artifacts for user review. Do not declare visual approval on the user's behalf.

- [ ] **Step 2: Run the complete portable verification gate**

Run:

```bash
devenv shell -- uv run --frozen pytest tests/e2e/model_free \
  --cov=satyrn_agent --cov-branch --cov-report=term-missing --cov-fail-under=100
devenv shell -- bash tests/ds4_tools_test.sh
devenv shell -- uv run --frozen prek run --all-files --show-diff-on-failure
```

Expected: model-free tests pass with 100% coverage, all 53 shell tests pass, and the
static gate exits 0. Workflow files are untouched, so a separate actionlint run is
not required beyond the complete static gate.

- [ ] **Step 3: Review the final diff and present visual evidence**

Check `git diff main...HEAD` for scoped changes, verify no upstream path changed,
and present the rendered dark/light/fallback results with the verification evidence.
Wait for the user's visual review before calling the integration complete.
