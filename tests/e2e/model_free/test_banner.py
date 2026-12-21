"""Satyrn startup artwork rendering contracts."""

from __future__ import annotations

import re
from io import StringIO

import pytest
from pydantic_ai_pax.ui.rendering import theme
from rich.console import Console

from satyrn_agent.banner import print_banner

_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_ART_ROW_WIDTHS = [94, 85, 92, 95, 95, 95, 95, 95, 95, 67, 95, 93]


def _render(width: int, *, background: str = "#000000", no_color: bool | None = None) -> str:
    stream = StringIO()
    console = Console(
        file=stream,
        width=width,
        force_terminal=True,
        color_system="truecolor",
        no_color=no_color,
    )
    with theme.use(lambda: "default", background=background):
        print_banner(console)
    return stream.getvalue()


def _visible_lines(output: str) -> list[str]:
    return _ANSI.sub("", output).splitlines()


@pytest.mark.parametrize("width", [80, 94])
def test_narrow_terminal_uses_plain_satyrn_fallback(width: int) -> None:
    """A wrong full-art threshold would wrap the banner on narrow terminals."""
    output = _render(width, no_color=True)

    assert _visible_lines(output) == ["SATYRN"]
    assert "38;2" not in output


@pytest.mark.parametrize("width", [95, 120, 160])
def test_full_artwork_keeps_approved_geometry_without_wrapping(width: int) -> None:
    """Width-dependent cropping, stretching, or wrapping would change these rows."""
    lines = _visible_lines(_render(width))

    assert [len(line) for line in lines] == _ART_ROW_WIDTHS
    joined = "\n".join(lines)
    for glyph in ("⣿", "⠠", "●", "✦"):
        assert glyph in joined


def test_light_background_selects_light_colors_without_changing_artwork() -> None:
    """Using one ANSI sample for both backgrounds would break light terminals."""
    dark = _render(95)
    light = _render(95, background="#FFFFFF")

    assert _visible_lines(light) == _visible_lines(dark)
    assert "\x1b[38;2;239;228;210m" in dark
    assert "\x1b[38;2;56;51;48m" in light
    assert "\x1b[38;2;239;228;210m" not in light
    assert "\x1b[38;2;56;51;48m" not in dark


def test_no_color_environment_preserves_unicode_artwork_without_escapes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Writing raw ANSI artwork directly would bypass the terminal color policy."""
    monkeypatch.setenv("NO_COLOR", "1")

    output = _render(95)

    assert "\x1b" not in output
    assert [len(line) for line in output.splitlines()] == _ART_ROW_WIDTHS
    assert "⣿" in output
