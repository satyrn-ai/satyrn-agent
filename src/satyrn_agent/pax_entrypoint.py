"""Start PAX with Satyrn branding before its first welcome is printed."""

from __future__ import annotations

from pydantic_ai_pax.__main__ import main as pax_main
from pydantic_ai_pax.ui.rendering import welcome

from .banner import print_banner


def main() -> None:
    """Install Satyrn branding, then run PAX's normal import-light entrypoint."""
    welcome.print_banner = print_banner  # ty: ignore[invalid-assignment] - PAX has no banner hook; replace it before startup.
    pax_main()


if __name__ == "__main__":
    main()
