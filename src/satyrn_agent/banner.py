"""Render Satyrn's approved startup artwork through PAX's terminal policies."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic_ai_pax.ui.rendering import theme
from rich.text import Text

from .banner_art import DARK_ARTWORK, LIGHT_ARTWORK

if TYPE_CHECKING:
    from rich.console import Console

_ART_WIDTH = 95


def print_banner(console: Console) -> None:
    """Print full artwork when it fits, or the compact wordmark otherwise."""
    with theme.branded():
        if console.width < _ART_WIDTH:
            console.print("SATYRN", style=theme.LOGO, soft_wrap=True)
            return
        artwork = LIGHT_ARTWORK if theme.light_background() is not None else DARK_ARTWORK
        for line in artwork:
            console.print(Text.from_ansi(line), soft_wrap=True)
