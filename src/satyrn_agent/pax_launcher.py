"""Reuse ds4-py's PAX launcher with Satyrn's child entrypoint."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

from ds4py import pax_launcher as upstream

if TYPE_CHECKING:
    import argparse
    import subprocess
    from collections.abc import Sequence

    from ds4py.agent_composition import AgentExtension


def run_pax(
    args: argparse.Namespace,
    *,
    extension: AgentExtension | None = None,
    argv: Sequence[str] = (),
    acp: bool = False,
) -> int:
    """Delegate every launch policy to ds4-py, changing only the module it runs."""
    original = upstream.subprocess

    def popen(command: list[str], *, env: dict[str, str]) -> subprocess.Popen[bytes]:
        command[2] = "satyrn_agent.pax_entrypoint"
        if acp:
            command.remove("--minimal")
            command.append("acp")
        return original.Popen(command, env=env)

    # PAX has no entrypoint hook. Scope the substitution to ds4-py's module instead of
    # patching the shared subprocess module or duplicating signal and cleanup policy.
    facade = SimpleNamespace(Popen=popen, TimeoutExpired=original.TimeoutExpired)
    upstream.subprocess = facade  # ty: ignore[invalid-assignment] - Scoped facade supplies the two attributes ds4-py uses.
    try:
        return upstream.run_pax(args, extension=extension, argv=argv)
    finally:
        upstream.subprocess = original
