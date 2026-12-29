"""Adapt local workspace shells, paths, and spill handles for Satyrn Agent."""

from __future__ import annotations

import os
import posixpath
from dataclasses import replace
from typing import TYPE_CHECKING, override

from ds4py import runtime as ds4_runtime
from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai.workspaces import (
    LocalWorkspaceBackend,
    Workspace,
    WrapperWorkspace,
)
from pydantic_ai_harness import ToolOutputLimits
from pydantic_ai_harness.tool_output_limits import WorkspaceOverflowStore

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from ds4py.agent import AgentComponents
    from ds4py.agent_composition import ToolProfile
    from ds4py.capabilities.context import ContextComposition
    from ds4py.model import DS4Model
    from pydantic_ai.capabilities import AbstractCapability
    from pydantic_ai.models import Model
    from pydantic_ai.tools import RunContext
    from pydantic_ai.workspaces import WorkspaceBackend, WorkspaceRef
    from pydantic_ai_harness.ask_user import Answerer as QuestionAnswerer

_HOOK_MARKER = "_satyrn_workspace_hook"


def _inside_root(path: str, root: str) -> bool:
    if path == root:
        return True
    return path.startswith(root.rstrip("/") + "/")


def normalize_workspace_absolute(path: str, root: str, aliases: tuple[str, ...] = ()) -> str:
    """Resolve a POSIX leading-slash path against the workspace root.

    A path inside an alias root maps to its target under the canonical root. A path already inside the canonical
    root stays unchanged. Another leading-slash path resolves from the root. Traversal outside raises PermissionError.
    """
    norm_root = posixpath.normpath(root)
    norm_path = posixpath.normpath(path)
    if _inside_root(norm_path, norm_root):
        return norm_path
    for alias in aliases:
        alias_root = posixpath.normpath(alias)
        if _inside_root(norm_path, alias_root):
            return posixpath.normpath(posixpath.join(norm_root, posixpath.relpath(norm_path, alias_root)))
    candidate = posixpath.normpath(posixpath.join(norm_root, path.lstrip("/")))
    if not _inside_root(candidate, norm_root):
        raise PermissionError(f"Path {path!r} escapes the workspace root.")
    return candidate


def child_shell_env(extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return extra command variables with TMPDIR from the process environment added."""
    env: dict[str, str] = {} if extra is None else dict(extra)
    tmpdir = os.environ.get("TMPDIR")
    if tmpdir is not None and tmpdir != "" and "TMPDIR" not in env:
        env["TMPDIR"] = tmpdir
    return env


class SatyrnWorkspace(WrapperWorkspace):
    """Resolve leading-slash workspace paths consistently for file tools and handles."""

    def __init__(self, wrapped: Workspace, *, lexical_root: str | None = None) -> None:
        super().__init__(wrapped)
        self._lexical_root = lexical_root

    @property
    def lexical_root(self) -> str | None:
        """Return the lexical workspace root spelling, when one was supplied."""
        return self._lexical_root

    @override
    def _transfers_through_file_methods(self) -> bool:
        return False

    @override
    async def resolve(self, path: str, *, base: str | None = None) -> str:
        if path.startswith("/"):
            root = await self.working_dir()
            aliases = () if self._lexical_root is None else (self._lexical_root,)
            target = normalize_workspace_absolute(path, root, aliases)
            return await super().resolve(target, base=root)
        return await super().resolve(path, base=base)


class SatyrnLocalWorkspace(LocalWorkspace[object]):
    """Pass TMPDIR to child shells and apply workspace path resolution."""

    @override
    def _backend(self) -> LocalWorkspaceBackend:
        return LocalWorkspaceBackend(self.working_dir, env=child_shell_env(self.env))

    @override
    def get_workspace(self, ctx: RunContext[object], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        selected = super().get_workspace(ctx, ref=ref)
        if selected is None:
            return None
        facade = selected if isinstance(selected, Workspace) else Workspace(selected)
        return SatyrnWorkspace(facade, lexical_root=str(self.working_dir))


class SatyrnWorkspaceOverflowStore(WorkspaceOverflowStore):
    """Read spill handles that name either a full host path or a workspace-relative path."""

    @override
    async def read(self, workspace: Workspace, handle: str) -> bytes:
        if handle.startswith("/"):
            target = self.workspace if self.workspace is not None else workspace
            working_dir = await target.working_dir()
            lexical_root = target.lexical_root if isinstance(target, SatyrnWorkspace) else None
            aliases = () if lexical_root is None else (lexical_root,)
            handle = normalize_workspace_absolute(handle, working_dir, aliases)
        return await super().read(workspace, handle)


def _replace_tool_limits(item: ToolOutputLimits) -> ToolOutputLimits:
    store = item.store
    if isinstance(store, SatyrnWorkspaceOverflowStore):
        return item
    if store is not None and not isinstance(store, WorkspaceOverflowStore):
        return item
    owner = store.workspace if isinstance(store, WorkspaceOverflowStore) else None
    return replace(item, store=SatyrnWorkspaceOverflowStore(workspace=owner))


def _replace_capability(item: AbstractCapability[object]) -> AbstractCapability[object]:
    if isinstance(item, SatyrnLocalWorkspace):
        return item
    if isinstance(item, LocalWorkspace):
        return SatyrnLocalWorkspace(
            working_dir=item.working_dir,
            read_only=item.read_only,
            authority=item.authority,
            path_authority=item.path_authority,
            env=item.env,
            id=item.id,
        )
    if isinstance(item, ToolOutputLimits):
        return _replace_tool_limits(item)
    return item


def repair_agent_components(components: AgentComponents, model: Model[object]) -> AgentComponents:
    """Replace workspace and spill capabilities, then rebuild the agent over them."""
    cache: dict[int, AbstractCapability[object]] = {}

    def mapped(item: AbstractCapability[object]) -> AbstractCapability[object]:
        key = id(item)
        if key not in cache:
            cache[key] = _replace_capability(item)
        return cache[key]

    all_items = [mapped(item) for item in components.components]
    hosted_items = [mapped(item) for item in components.hosted_components]
    components.components = all_items
    components.hosted_components = hosted_items
    components.agent = Agent(model, capabilities=all_items, instructions=components.instructions)
    return components


def install_workspace_runtime() -> None:
    """Install the workspace adapter on the ds4-py runtime composition hook once."""
    current = ds4_runtime.build_agent_components
    if getattr(current, _HOOK_MARKER, False):
        return

    def build_components(  # noqa: PLR0913 - Mirror the ds4-py composition hook signature.
        model: DS4Model,
        project_dir: str | Path,
        *,
        read_only: bool = False,
        system: str | None = None,
        interactive: bool = False,
        question_answerer: QuestionAnswerer | None = None,
        session_dir: str | Path | None = None,
        context: ContextComposition | None = None,
        tool_profile: ToolProfile = "auto",
    ) -> AgentComponents:
        components = current(
            model,
            project_dir,
            read_only=read_only,
            system=system,
            interactive=interactive,
            question_answerer=question_answerer,
            session_dir=session_dir,
            context=context,
            tool_profile=tool_profile,
        )
        return repair_agent_components(components, model)

    setattr(build_components, _HOOK_MARKER, True)
    ds4_runtime.build_agent_components = build_components  # ty: ignore[invalid-assignment] - Satyrn composition hook.
