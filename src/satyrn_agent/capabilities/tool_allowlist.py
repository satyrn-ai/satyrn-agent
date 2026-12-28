"""Expose only an explicit allowlist of tools for a Satyrn Agent eval arm."""

from __future__ import annotations

from dataclasses import KW_ONLY, dataclass
from typing import TYPE_CHECKING, override

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.toolsets import FilteredToolset

if TYPE_CHECKING:
    from pydantic_ai.tools import RunContext, ToolDefinition
    from pydantic_ai.toolsets import AbstractToolset


@dataclass
class ToolAllowlist(AbstractCapability[object]):
    """Hide every tool whose name is not in the configured allowlist."""

    _: KW_ONLY
    allowed: tuple[str, ...]
    id: str | None = "tool_allowlist"

    @override
    def get_wrapper_toolset(self, toolset: AbstractToolset[object]) -> AbstractToolset[object]:
        allowed = frozenset(self.allowed)

        def is_allowed(_ctx: RunContext[object], tool_def: ToolDefinition) -> bool:
            return tool_def.name in allowed

        return FilteredToolset(toolset, filter_func=is_allowed)
