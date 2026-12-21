"""Adapt Satyrn's runtime controller to Pax commands and status segments."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ds4py.agent_composition import PaxContributions
from pydantic_ai_pax.plugins import Command

if TYPE_CHECKING:
    from .controller import RuntimeController


def pax_contributions(controller: RuntimeController) -> PaxContributions:
    """Expose the controller's existing operations without duplicating their policy."""

    def dflash(args: list[str]) -> str:
        return controller.set_dflash(*args)

    def mtp(args: list[str]) -> str:
        return controller.set_mtp(*args)

    def think_budget(args: list[str]) -> str:
        return controller.set_think_budget(*args)

    def mtp_status() -> str:
        return controller.mtp_status_text() if controller.mtp_visible else ""

    return PaxContributions(
        commands=[
            Command(name="dflash", description="Set DFlash mode", handler=dflash),
            Command(name="mtp", description="Set built-in MTP mode", handler=mtp),
            Command(name="think-budget", description="Set the soft think budget", handler=think_budget),
        ],
        status_segments=(controller.status_text, mtp_status),
    )
