"""Adapt local workspace shells, file tool paths, and spill handles for Satyrn Agent."""

from __future__ import annotations

import os
import posixpath
from dataclasses import replace
from typing import TYPE_CHECKING, override

from ds4py import runtime as ds4_runtime
from ds4py.capabilities.file_system import DS4FileSystem
from ds4py.capabilities.pi_profile import PiProfile
from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai.exceptions import ModelRetry
from pydantic_ai.toolsets import WrapperToolset
from pydantic_ai.workspaces import LocalWorkspaceBackend, Workspace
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
    from pydantic_ai.toolsets import AbstractToolset, ToolsetTool
    from pydantic_ai_harness.ask_user import Answerer as QuestionAnswerer

_HOOK_MARKER = "_satyrn_workspace_hook"


def _inside_root(path: str, root: str) -> bool:
    if path == root:
        return True
    return path.startswith(root.rstrip("/") + "/")


def normalize_workspace_absolute(path: str, root: str) -> str:
    """Resolve a POSIX leading-slash path against the workspace root.

    A path already inside the root stays unchanged. Another leading-slash path names a target relative to the
    root. Traversal that leaves the root raises PermissionError.
    """
    norm_root = posixpath.normpath(root)
    norm_path = posixpath.normpath(path)
    if _inside_root(norm_path, norm_root):
        return norm_path
    candidate = posixpath.normpath(posixpath.join(norm_root, path.lstrip("/")))
    if not _inside_root(candidate, norm_root):
        raise PermissionError(f"Path {path!r} escapes the workspace root.")
    return candidate


async def _resolve_leading_slash(path: str, workspace: Workspace) -> str:
    """Map a leading-slash tool path or handle to a canonical path inside the workspace."""
    working_dir = posixpath.normpath(await workspace.working_dir())
    real = posixpath.normpath(await workspace.realpath(path))
    if _inside_root(real, working_dir):
        return real
    return normalize_workspace_absolute(path, working_dir)


def child_shell_env(extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return extra command variables with TMPDIR from the process environment added."""
    env: dict[str, str] = {} if extra is None else dict(extra)
    tmpdir = os.environ.get("TMPDIR")
    if tmpdir is not None and tmpdir != "" and "TMPDIR" not in env:
        env["TMPDIR"] = tmpdir
    return env


class SatyrnLocalWorkspace(LocalWorkspace[object]):
    """Pass TMPDIR from the process environment to local workspace child shells."""

    @override
    def _backend(self) -> LocalWorkspaceBackend:
        return LocalWorkspaceBackend(self.working_dir, env=child_shell_env(self.env))


class _WorkspacePathToolset(WrapperToolset[object]):
    """Normalize leading-slash path arguments at the native file tool boundary."""

    @override
    async def call_tool(
        self,
        name: str,
        tool_args: dict[str, object],
        ctx: RunContext[object],
        tool: ToolsetTool[object],
    ) -> object:
        path_arg = tool_args.get("path")
        if isinstance(path_arg, str) and path_arg.startswith("/"):
            try:
                target = await _resolve_leading_slash(path_arg, ctx.workspace)
            except (PermissionError, ValueError) as error:
                raise ModelRetry(str(error)) from error
            tool_args = {**tool_args, "path": target}
        return await super().call_tool(name, tool_args, ctx, tool)


class SatyrnFileSystem(DS4FileSystem):
    """Keep stock DS4FileSystem behavior and normalize leading-slash file tool paths."""

    @override
    def get_toolset(self) -> AbstractToolset[object]:
        return _WorkspacePathToolset(super().get_toolset())


class SatyrnPiProfile(PiProfile):
    """Apply leading-slash path normalization to the four Pi file tools."""

    @override
    def get_toolset(self) -> AbstractToolset[object]:
        return _WorkspacePathToolset(super().get_toolset())


class SatyrnWorkspaceOverflowStore(WorkspaceOverflowStore):
    """Read spill handles that name either a full host path or a workspace-relative path."""

    @override
    async def read(self, workspace: Workspace, handle: str) -> bytes:
        if handle.startswith("/"):
            target = self.workspace if self.workspace is not None else workspace
            facade = target if isinstance(target, Workspace) else Workspace(target)
            handle = await _resolve_leading_slash(handle, facade)
        return await super().read(workspace, handle)


def _replace_file_system(item: DS4FileSystem) -> DS4FileSystem:
    if isinstance(item, SatyrnFileSystem):
        return item
    return SatyrnFileSystem(
        id=item.id,
        description=item.description,
        defer_loading=item.defer_loading,
        root_dir=item.root_dir,
        working_dir=item.working_dir,
        cwd=item.cwd,
        allowed_patterns=item.allowed_patterns,
        denied_patterns=item.denied_patterns,
        read_only_patterns=item.read_only_patterns,
        max_read_lines=item.max_read_lines,
        max_read_chars=item.max_read_chars,
        max_line_chars=item.max_line_chars,
        max_image_side=item.max_image_side,
        max_media_bytes=item.max_media_bytes,
        max_list_results=item.max_list_results,
        max_search_results=item.max_search_results,
        max_find_results=item.max_find_results,
        read_only=item.read_only,
        content_hashes=item.content_hashes,
        tools=item.tools,
        max_retries=item.max_retries,
        protected_patterns=item.protected_patterns,
    )


def _replace_tool_limits(item: ToolOutputLimits) -> ToolOutputLimits:
    store = item.store
    if isinstance(store, SatyrnWorkspaceOverflowStore):
        return item
    if store is not None and not isinstance(store, WorkspaceOverflowStore):
        return item
    owner = store.workspace if isinstance(store, WorkspaceOverflowStore) else None
    return replace(item, store=SatyrnWorkspaceOverflowStore(workspace=owner))


def _replace_local_workspace(item: LocalWorkspace) -> LocalWorkspace:
    if isinstance(item, SatyrnLocalWorkspace):
        return item
    return SatyrnLocalWorkspace(
        working_dir=item.working_dir,
        read_only=item.read_only,
        authority=item.authority,
        path_authority=item.path_authority,
        env=item.env,
        id=item.id,
    )


def _replace_pi_profile(item: PiProfile, project_dir: str | Path) -> PiProfile:
    if isinstance(item, SatyrnPiProfile):
        return item
    return SatyrnPiProfile(project_dir)


def _replace_capability(item: AbstractCapability[object], project_dir: str | Path) -> AbstractCapability[object]:
    if isinstance(item, LocalWorkspace):
        return _replace_local_workspace(item)
    if isinstance(item, DS4FileSystem):
        return _replace_file_system(item)
    if isinstance(item, PiProfile):
        return _replace_pi_profile(item, project_dir)
    if isinstance(item, ToolOutputLimits):
        return _replace_tool_limits(item)
    return item


def repair_agent_components(
    components: AgentComponents, model: Model[object], project_dir: str | Path
) -> AgentComponents:
    """Replace workspace, file system, and spill capabilities, then rebuild the agent."""
    cache: dict[int, AbstractCapability[object]] = {}

    def mapped(item: AbstractCapability[object]) -> AbstractCapability[object]:
        key = id(item)
        if key not in cache:
            cache[key] = _replace_capability(item, project_dir)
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
        return repair_agent_components(components, model, project_dir)

    setattr(build_components, _HOOK_MARKER, True)
    ds4_runtime.build_agent_components = build_components  # ty: ignore[invalid-assignment] - Satyrn composition hook.
