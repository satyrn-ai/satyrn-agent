# Satyrn startup banner design

## Intent

Replace the ds4py-branded banner shown by `satyrn-agent --ui pax` with the
approved Satyrn artwork. The artwork is a fixed visual asset, not a new design
exercise. Startup behavior other than the banner must remain unchanged.

## Approved artwork

The source samples are `ink-dark.ans` and `ink-light.ans`, with
`ink-dark.png` as the visual reference. Their twelve nonblank rows preserve:

- the Braille planet, tilted ring, dotted orbit, and small moon;
- the handwritten Braille SATYRN lettering;
- the cream-to-gold gradient and subtle deterministic starfield;
- the existing spacing and a maximum visible width of 95 columns.

The repository will contain both ANSI-colored samples as Python string data.
Leading and trailing blank sample lines are excluded. Runtime code will not
read `/tmp`, process images, load fonts, or generate artwork.

## Goals

- Print the approved dark or light artwork at terminal widths of at least 95
  columns without wrapping, cropping, or stretching it.
- Use Rich's ANSI parsing and console color handling so Unicode, truecolor,
  reduced-color output, and `NO_COLOR` follow the existing terminal settings.
- Select the light sample under PAX's existing light-background theme scope;
  otherwise use the dark sample.
- Print a single `SATYRN` wordmark with PAX's existing logo style below 95
  columns. This is the permitted compact fallback and needs no new artwork.
- Leave the 95-column artwork unchanged on wider terminals. Starfield
  extension is optional and is not needed for this integration.
- Mark banner output as branding so PAX transcript repainting does not recolor
  it as ordinary themed UI.

## Non-goals and anti-goals

- Do not redesign, regenerate, stretch, or crop the approved artwork.
- Do not add image-processing, font-generation, or new runtime dependencies.
- Do not modify upstream ds4-py or PAX source files.
- Do not change version text, hints, prompts, commands, settings, session
  lifecycle, noninteractive behavior, or the stock UI.
- Do not extend the starfield randomly or stretch the planet and lettering on
  wide terminals.

## Current integration constraint

`satyrn-agent --ui pax` delegates to ds4-py, which starts a fresh Python process
with `ds4py.pax_entrypoint`. That entrypoint installs ds4-py's banner before
PAX prints its welcome. A banner patch in the parent process cannot affect the
child. PAX prints the welcome before it constructs the ds4 plugin, so the
existing `SatyrnAgentExtension.configure_pax` hook is also too late.

## Approaches

1. **Satyrn entrypoint plus a narrow launcher adapter (selected).** Add a
   Satyrn PAX entrypoint that replaces `welcome.print_banner`, following the
   ds4-py example. Route the PAX branch of Satyrn's CLI through a wrapper around
   ds4-py's pinned `run_pax`. The wrapper temporarily gives that launcher a
   subprocess facade whose `Popen` changes only the module name to
   `satyrn_agent.pax_entrypoint`; it restores the original module reference in
   `finally`. This retains ds4-py's option validation, settings, environment,
   signal forwarding, exit statuses, and cleanup without copying them.
2. **Copy the ds4-py launcher.** This is direct but duplicates roughly 190
   lines of settings and process lifecycle policy. The copy could drift from
   the pinned implementation and would need many tests unrelated to the banner.
3. **Patch only the parent or plugin hook.** This is smaller but cannot work:
   the child does not inherit in-process patches, and PAX prints the banner
   before plugin construction.

The launcher adapter is a scoped runtime composition hook, not an upstream
source edit. The existing real PAX child tests remain the integration guard;
targeted tests also verify that only the entrypoint changes and that the
adapter restores upstream state after success and failure.

## Components

- `satyrn_agent.banner_art`: immutable dark and light ANSI artwork tuples.
- `satyrn_agent.banner`: choose artwork by PAX background and console width,
  parse it with `rich.text.Text.from_ansi`, and print with soft wrapping.
- `satyrn_agent.pax_entrypoint`: install the Satyrn renderer in PAX's welcome
  module, then run PAX's normal import-light entrypoint.
- `satyrn_agent.pax_launcher`: delegate to ds4-py's launcher while substituting
  only the child entrypoint and restoring its subprocess reference afterward.
- `satyrn_agent.cli`: preserve ds4-py's parser, validation, stock command, and
  error handling, but route `--ui pax` through the Satyrn launcher.

## Verification

Behavior tests will use independent assertions for row count, maximum visible
width, absence of wrapping, representative dark/light colors, `NO_COLOR`, and
the 80-column fallback. They will not compare the output with a duplicate copy
of the artwork. Existing real PAX child tests will additionally require the
plain `SATYRN` fallback in captured nonterminal output.

Manual visual checks will render the integrated banner at 80, 95, 120, and 160
columns in dark, light, and color-disabled modes. The 95-column dark and light
outputs will be compared with the approved samples. The full model-free
coverage gate, portable shell suite, static checks, and relevant existing PAX
tests must run before completion. Rendered results will be presented for visual
review before the integration is called complete.
