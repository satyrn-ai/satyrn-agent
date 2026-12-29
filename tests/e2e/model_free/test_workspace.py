from __future__ import annotations

import asyncio
import os
import re
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest
from ds4py import runtime as ds4_runtime
from ds4py.agent import AgentComponents
from ds4py.capabilities.file_system import DS4FileSystem
from ds4py.capabilities.pi_profile import PiProfile
from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability, LocalWorkspace
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.workspaces import LocalWorkspaceBackend, Workspace, WorkspaceRef
from pydantic_ai_harness import Shell, ToolOutputLimits
from pydantic_ai_harness.file_system import _toolset as fs_toolset
from pydantic_ai_harness.file_system._ripgrep import RipgrepNotFoundError
from pydantic_ai_harness.tool_output_limits import Band, LocalFileOverflowStore, Spill, WorkspaceOverflowStore

from satyrn_agent.capabilities.workspace import (
    SatyrnFileSystem,
    SatyrnLocalWorkspace,
    SatyrnWorkspaceOverflowStore,
    child_shell_env,
    install_workspace_runtime,
    normalize_workspace_absolute,
    repair_agent_components,
)
from satyrn_agent.cli import SatyrnAgentExtension

if TYPE_CHECKING:
    from ds4py.agent_composition import ToolProfile
    from ds4py.capabilities.compaction import LLMCompaction
    from ds4py.capabilities.context import ContextComposition
    from ds4py.model import DS4Model
    from pydantic_ai.tools import RunContext
    from pydantic_ai_harness.ask_user import Answerer as QuestionAnswerer

_TOOLS = [
    "read_file",
    "write_file",
    "edit_file",
    "search_files",
    "find_files",
    "create_directory",
    "file_info",
]


@pytest.fixture(autouse=True)
def _restore_component_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ds4_runtime, "build_agent_components", ds4_runtime.build_agent_components)


def _scripted_model(calls: list[tuple[str, dict[str, object]]]) -> FunctionModel:
    def respond(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        answered = {
            part.tool_call_id
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        }
        for index, (name, args) in enumerate(calls):
            if f"call-{index}" not in answered:
                return ModelResponse(parts=[ToolCallPart(tool_name=name, args=args, tool_call_id=f"call-{index}")])
        return ModelResponse(parts=[TextPart(content="done")])

    return FunctionModel(respond)


def _stock_components(
    model: Model[object], project_dir: Path, *, limits: ToolOutputLimits | None = None
) -> AgentComponents:
    caps: list[AbstractCapability[object]] = [
        LocalWorkspace(str(project_dir)),
        DS4FileSystem(
            tools=list(_TOOLS),
            root_dir=str(project_dir),
            content_hashes=True,
            read_only=False,
            max_read_lines=160,
            max_read_chars=50_000,
        ),
        limits if limits is not None else ToolOutputLimits(),
        Shell(),
    ]
    return AgentComponents(
        agent=Agent(model, capabilities=caps, instructions="test instructions"),
        components=caps,
        hosted_components=[caps[0], caps[1]],
        compactor=cast("LLMCompaction", object()),
        instructions="test instructions",
    )


async def _agent_texts(agent: Agent[object, str]) -> list[str]:
    result = await agent.run("go")
    texts: list[str] = []
    for message in result.all_messages():
        if not isinstance(message, ModelRequest):
            continue
        for part in message.parts:
            if isinstance(part, ToolReturnPart):
                content = part.content
                texts.append(content if isinstance(content, str) else repr(content))
    return texts


async def _run_texts(model: FunctionModel, capabilities: list[AbstractCapability[object]]) -> list[str]:
    return await _agent_texts(Agent(model, capabilities=capabilities, instructions="test", retries=10))


def test_child_shell_receives_tmpdir_and_mktemp_uses_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = tmp_path / "ws"
    scratch = tmp_path / "trial-scratch"
    project.mkdir()
    scratch.mkdir()
    monkeypatch.setenv("TMPDIR", str(scratch))

    cap = SatyrnLocalWorkspace(str(project))
    backend = cap.get_workspace(cast("RunContext[object]", SimpleNamespace()), ref=None)
    assert backend is not None
    workspace = backend if isinstance(backend, Workspace) else Workspace(backend)
    mktemp = "mktemp" if sys.platform != "darwin" else 'mktemp "$TMPDIR/tmp.XXXXXX"'
    result = asyncio.run(workspace.run(f'printf "%s\\n" "${{TMPDIR-unset}}"; {mktemp}', shell=True))
    lines = result.stdout.splitlines()
    assert result.exit_code == 0
    assert lines[0] == str(scratch)
    created = Path(lines[1])
    try:
        assert created.parent.resolve() == scratch.resolve()
        assert created.is_file()
    finally:
        created.unlink(missing_ok=True)


def test_search_files_uses_tmpdir_in_restricted_child_shell(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = tmp_path / "ws"
    scratch = tmp_path / "trial-scratch"
    bin_dir = tmp_path / "bin"
    project.mkdir()
    scratch.mkdir()
    bin_dir.mkdir()
    (project / "app.py").write_text("needle_alpha = 1\n")

    real_mktemp = shutil.which("mktemp")
    assert real_mktemp is not None
    guard = bin_dir / "mktemp"
    guard.write_text(
        "#!/bin/sh\n"
        f'if [ "${{TMPDIR:-}}" != "{scratch}" ]; then\n'
        '  echo "mktemp: mkstemp failed on ${TMPDIR:-/tmp}/tmp.fake: Operation not permitted" >&2\n'
        "  exit 1\n"
        "fi\n"
        f'exec "{real_mktemp}" "$@"\n'
    )
    guard.chmod(0o755)
    monkeypatch.setenv("TMPDIR", str(scratch))
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")

    async def no_ripgrep(*args: object, **kwargs: object) -> object:
        raise RipgrepNotFoundError

    monkeypatch.setattr(fs_toolset, "run_ripgrep", no_ripgrep)
    model = _scripted_model([("search_files", {"pattern": "needle_alpha", "path": "."})])
    components = _stock_components(model, project)
    repaired = repair_agent_components(components, model, tmp_path)

    texts = asyncio.run(_agent_texts(repaired.agent))
    joined = "\n".join(texts)
    assert "needle_alpha" in joined
    assert "mktemp" not in joined
    assert "POSIX search failed" not in joined


@pytest.mark.parametrize(
    ("tool_name", "args", "expected"),
    [
        ("read_file", {"path": "/app.py"}, "needle_alpha"),
        ("read_file", {"path": "/sub/file.py"}, "needle_beta"),
        ("read_file", {"path": "app.py"}, "needle_alpha"),
        ("search_files", {"pattern": "needle_alpha"}, "needle_alpha"),
        ("search_files", {"path": "/app.py", "pattern": "needle_alpha"}, "needle_alpha"),
        ("search_files", {"path": "/sub/file.py", "pattern": "needle_beta"}, "needle_beta"),
        ("search_files", {"path": "/sub", "pattern": "needle_beta"}, "needle_beta"),
    ],
)
def test_leading_slash_paths_resolve_in_native_file_tools(
    tmp_path: Path, tool_name: str, args: dict[str, object], expected: str
) -> None:
    project = tmp_path / "ws"
    (project / "sub").mkdir(parents=True)
    (project / "app.py").write_text("needle_alpha = 1\n")
    (project / "sub" / "file.py").write_text("needle_beta = 2\n")

    cap = SatyrnLocalWorkspace(str(project))
    files = SatyrnFileSystem(tools=list(_TOOLS), root_dir=str(project), max_read_lines=160)
    model = _scripted_model([(tool_name, args)])
    texts = asyncio.run(_run_texts(model, [cap, files]))
    assert len(texts) == 1
    assert expected in texts[0]
    assert "outside root_dir" not in texts[0]


def test_absolute_path_inside_workspace_is_not_double_prefixed(tmp_path: Path) -> None:
    project = tmp_path / "ws"
    project.mkdir()
    (project / "app.py").write_text("unique_inside_value = 42\n")
    cap = SatyrnLocalWorkspace(str(project))
    model = _scripted_model([("read_file", {"path": str(project / "app.py")})])
    files = SatyrnFileSystem(tools=["read_file"], root_dir=str(project))
    texts = asyncio.run(_run_texts(model, [cap, files]))
    assert len(texts) == 1
    assert "unique_inside_value = 42" in texts[0]


def test_workspace_escape_and_host_absolute_paths_are_rejected_safely(tmp_path: Path) -> None:
    project = tmp_path / "ws"
    project.mkdir()
    (project / "app.py").write_text("safe content\n")
    secret = tmp_path / "outside_secret.txt"
    secret.write_text("TOP_SECRET_OUTSIDE_TOKEN\n")
    (project / "link_out").symlink_to(secret)
    host_passwd = Path("/etc/passwd").read_text()[:200]

    cap = SatyrnLocalWorkspace(str(project))
    files = SatyrnFileSystem(tools=list(_TOOLS), root_dir=str(project))
    model = _scripted_model(
        [
            ("read_file", {"path": "/../outside_secret.txt"}),
            ("search_files", {"pattern": "TOP_SECRET", "path": "/../outside_secret.txt"}),
            ("read_file", {"path": "/link_out"}),
            ("read_file", {"path": "/bad\u0000path"}),
            ("read_file", {"path": "/etc/passwd"}),
            ("search_files", {"pattern": "root", "path": "/etc/passwd"}),
        ]
    )
    texts = asyncio.run(_run_texts(model, [cap, files]))
    assert len(texts) == 6
    joined = "\n".join(texts)
    assert "TOP_SECRET_OUTSIDE_TOKEN" not in joined
    assert host_passwd not in joined
    assert "root:x:0:0:" not in joined

    with pytest.raises(PermissionError):
        normalize_workspace_absolute("/../outside_secret.txt", str(project.resolve()))


def test_spill_file_is_readable_through_read_file_and_store_handle(tmp_path: Path) -> None:
    project = tmp_path / "ws"
    project.mkdir()
    payload = "PAYLOAD_TOKEN_" + ("abcde\n" * 1000)
    (project / "big.txt").write_text(payload)

    custom_band = [Band(over=200, action=Spill())]
    limits = ToolOutputLimits(bands=custom_band)
    files = SatyrnFileSystem(tools=["read_file"], root_dir=str(project), max_read_lines=160, max_read_chars=50_000)
    holder: dict[str, str] = {}

    def spill_then_handle(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        returns = [
            part.content
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, ToolReturnPart) and isinstance(part.content, str)
        ]
        if not returns:
            return ModelResponse(
                parts=[ToolCallPart(tool_name="read_file", args={"path": "big.txt"}, tool_call_id="t0")]
            )
        if "handle" not in holder:
            match = re.search(r"stored to handle '([^']+)'", returns[0])
            assert match is not None
            holder["handle"] = match.group(1)
            wd = str(project.resolve())
            leading_handle = holder["handle"][len(wd) :]
            assert leading_handle.startswith("/.pydantic-ai-harness/tool-output/")
            return ModelResponse(
                parts=[ToolCallPart(tool_name="read_file", args={"path": leading_handle}, tool_call_id="t1")]
            )
        return ModelResponse(parts=[TextPart(content="done")])

    model = FunctionModel(spill_then_handle)
    components = _stock_components(model, project, limits=limits)
    components.components = [LocalWorkspace(str(project)), files, limits]
    components.hosted_components = list(components.components[:2])
    repaired = repair_agent_components(components, model, tmp_path)
    repaired_limits = next(item for item in repaired.components if isinstance(item, ToolOutputLimits))
    assert next(iter(repaired_limits.bands)).over == 200

    texts = asyncio.run(_agent_texts(repaired.agent))
    assert len(texts) == 2
    assert "stored to handle" in texts[0]
    assert "PAYLOAD_TOKEN_" in texts[1]
    assert "is outside root_dir" not in texts[1]


def test_workspace_overflow_store_read_handle_forms(tmp_path: Path) -> None:
    project = tmp_path / "ws"
    project.mkdir()
    store = SatyrnWorkspaceOverflowStore()
    workspace = Workspace(LocalWorkspaceBackend(str(project)))

    async def exercise() -> None:
        handle = await store.write(workspace, "run/call.0", b"spill-bytes")
        working_dir = await workspace.working_dir()
        assert handle.startswith(working_dir + "/")
        assert await store.read(workspace, handle) == b"spill-bytes"
        leading_handle = handle[len(working_dir) :]
        assert leading_handle.startswith("/.pydantic-ai-harness/tool-output/")
        assert await store.read(workspace, leading_handle) == b"spill-bytes"
        assert await store.read(workspace, "run/call.0") == b"spill-bytes"
        owned_store = SatyrnWorkspaceOverflowStore(workspace=workspace)
        assert await owned_store.read(workspace, leading_handle) == b"spill-bytes"
        backend_store = SatyrnWorkspaceOverflowStore(workspace=LocalWorkspaceBackend(str(project)))
        assert await backend_store.read(workspace, leading_handle) == b"spill-bytes"

        with pytest.raises(PermissionError):
            await store.read(workspace, "/../outside")
        with pytest.raises(PermissionError):
            await store.read(workspace, "/etc/passwd")
        with pytest.raises(PermissionError):
            await store.read(workspace, "../../outside")

    asyncio.run(exercise())


def test_child_shell_env_preserves_explicit_tmpdir(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TMPDIR", "/environ/tmp")
    assert child_shell_env() == {"TMPDIR": "/environ/tmp"}
    assert child_shell_env({"A": "1"}) == {"A": "1", "TMPDIR": "/environ/tmp"}
    assert child_shell_env({"TMPDIR": "/explicit/tmp"}) == {"TMPDIR": "/explicit/tmp"}
    monkeypatch.setenv("TMPDIR", "")
    assert child_shell_env() == {}
    monkeypatch.delenv("TMPDIR")
    assert child_shell_env({"B": "2"}) == {"B": "2"}


def test_local_workspace_get_workspace_paths_and_policies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    plain = SatyrnLocalWorkspace(str(tmp_path))
    backend_plain = plain.get_workspace(cast("RunContext[object]", SimpleNamespace()), ref=None)
    assert backend_plain is not None
    plain_ws = backend_plain if isinstance(backend_plain, Workspace) else Workspace(backend_plain)
    assert plain_ws.read_only is False

    readonly = SatyrnLocalWorkspace(str(tmp_path), read_only=True)
    backend_ro = readonly.get_workspace(cast("RunContext[object]", SimpleNamespace()), ref=None)
    assert backend_ro is not None
    wrapped_ro = backend_ro if isinstance(backend_ro, Workspace) else Workspace(backend_ro)
    assert wrapped_ro.read_only is True
    with pytest.raises(PermissionError):
        asyncio.run(wrapped_ro.write_bytes("denied.txt", b"no"))

    ctx = cast("RunContext[object]", SimpleNamespace())
    mismatch = plain.get_workspace(ctx, ref=WorkspaceRef(provider="local", id=str(tmp_path / "other")))
    assert mismatch is None


def test_repair_agent_components_preserves_custom_stores_and_idempotence(
    tmp_path: Path,
) -> None:
    model = _scripted_model([])
    components = _stock_components(model, tmp_path)
    ws_item = LocalWorkspace(str(tmp_path), read_only=True, env={"KEEP": "yes"})
    custom_backend = Workspace(LocalWorkspaceBackend(str(tmp_path)))
    custom_store_limits = ToolOutputLimits(store=WorkspaceOverflowStore(workspace=custom_backend))
    already_store = SatyrnWorkspaceOverflowStore()
    already_limits = ToolOutputLimits(store=already_store)
    local_file_limits = ToolOutputLimits(store=LocalFileOverflowStore())
    already_ws = SatyrnLocalWorkspace(str(tmp_path))

    components.components = [
        ws_item,
        custom_store_limits,
        already_limits,
        local_file_limits,
        already_ws,
    ]
    components.hosted_components = [ws_item, custom_store_limits]
    repaired = repair_agent_components(components, model, tmp_path)
    assert repaired is components
    assert repaired.hosted_components[0] is repaired.components[0]
    assert isinstance(repaired.components[0], SatyrnLocalWorkspace)
    assert repaired.components[0].env == {"KEEP": "yes"}
    assert repaired.components[0].read_only is True
    store_limits = cast("ToolOutputLimits", repaired.components[1])
    assert isinstance(store_limits.store, SatyrnWorkspaceOverflowStore)
    assert store_limits.store.workspace is custom_backend
    assert repaired.components[2] is already_limits
    assert repaired.components[3] is local_file_limits
    assert repaired.components[4] is already_ws

    twice = repair_agent_components(repaired, model, tmp_path)
    assert twice.components == repaired.components


def test_symlinked_workspace_root_supports_relative_leading_and_absolute_paths(tmp_path: Path) -> None:
    real_parent = tmp_path / "real"
    real_parent.mkdir()
    real_ws = real_parent / "ws"
    real_ws.mkdir()
    (real_ws / "app.py").write_text("symlink_ws_value = 7\n")
    link_parent = tmp_path / "link"
    link_parent.symlink_to(real_parent, target_is_directory=True)
    lexical_ws = link_parent / "ws"
    lexical_str = str(lexical_ws)
    canonical_str = str(real_ws.resolve())
    assert lexical_str != canonical_str

    cap = SatyrnLocalWorkspace(lexical_str)
    files = SatyrnFileSystem(tools=["read_file", "search_files"], root_dir=lexical_str, max_read_lines=160)
    model = _scripted_model(
        [
            ("read_file", {"path": "app.py"}),
            ("read_file", {"path": "/app.py"}),
            ("read_file", {"path": str(lexical_ws / "app.py")}),
            ("read_file", {"path": str(Path(canonical_str) / "app.py")}),
            ("search_files", {"path": "/app.py", "pattern": "symlink_ws_value"}),
        ]
    )
    texts = asyncio.run(_run_texts(model, [cap, files]))
    assert len(texts) == 5
    for text in texts[:4]:
        assert "symlink_ws_value = 7" in text
    assert "symlink_ws_value" in texts[4]
    assert "outside" not in "\n".join(texts)


def test_symlinked_lexical_spill_handle_reads_through_store(tmp_path: Path) -> None:
    real_parent = tmp_path / "real"
    real_parent.mkdir()
    real_ws = real_parent / "ws"
    real_ws.mkdir()
    lexical_root = tmp_path / "link"
    lexical_root.symlink_to(real_parent, target_is_directory=True)
    lexical_ws = lexical_root / "ws"

    workspace = Workspace(LocalWorkspaceBackend(str(lexical_ws)))
    store = SatyrnWorkspaceOverflowStore()

    async def exercise() -> None:
        handle = await store.write(workspace, "run/call.0", b"lexical-spill")
        working_dir = await workspace.working_dir()
        canonical_rel = handle[len(working_dir) :]
        lexical_handle = str(lexical_ws) + canonical_rel
        assert lexical_handle.startswith(str(lexical_ws))
        assert await store.read(workspace, lexical_handle) == b"lexical-spill"
        plain_facade = Workspace(Workspace(LocalWorkspaceBackend(str(real_ws))))
        assert await store.read(plain_facade, canonical_rel) == b"lexical-spill"

    asyncio.run(exercise())


def test_external_skills_repo_context_and_host_resolve_survive_repair(tmp_path: Path) -> None:
    from pydantic_ai_harness import RepoContext, Skills
    from pydantic_ai_harness.repo_context._loader import (
        discover_autoload_files,
        find_root,
    )

    repo = tmp_path / "repo"
    sub = repo / "sub"
    (repo / ".git").mkdir(parents=True)
    sub.mkdir()
    (repo / "AGENTS.md").write_text("ANCESTOR_RULE_TOKEN\n")
    (sub / "app.py").write_text("needle_alpha = 1\n")
    external_skills = tmp_path / "external_skills"
    skill_dir = external_skills / "myskill"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text("---\nname: myskill\ndescription: External test skill\n---\nbody\n")

    model = _scripted_model([])
    components = _stock_components(model, sub)
    components.components = [
        *components.components,
        Skills(directories=[str(external_skills)], missing_directories="skip"),
        RepoContext(),
    ]
    repaired = repair_agent_components(components, model, tmp_path)
    ws_cap = next(item for item in repaired.components if isinstance(item, LocalWorkspace))
    wb = ws_cap.get_workspace(cast("RunContext[object]", SimpleNamespace()), ref=None)
    assert wb is not None
    facade = wb if isinstance(wb, Workspace) else Workspace(wb)

    async def check_external_capabilities() -> None:
        assert await facade.resolve(str(external_skills)) == str(external_skills)
        skills = Skills(directories=[str(external_skills)], missing_directories="skip")
        catalog = await skills.load(facade)
        assert [item.name for item in catalog.skills] == ["myskill"]

        wd = Path(await facade.working_dir())
        root = await find_root(facade, wd, [".git"])
        assert root is not None
        assert root.resolve() == repo.resolve()
        loaded, _ = await discover_autoload_files(facade, wd, tmp_path, ["AGENTS.md"])
        assert loaded

    asyncio.run(check_external_capabilities())

    files = next(item for item in repaired.components if isinstance(item, DS4FileSystem))
    run_model = _scripted_model([("read_file", {"path": "/app.py"})])
    texts = asyncio.run(_run_texts(run_model, [ws_cap, files]))
    assert len(texts) == 1
    assert "needle_alpha = 1" in texts[0]


def test_pi_profile_leading_slash_read_and_edit_through_repair(tmp_path: Path) -> None:

    project = tmp_path / "ws"
    project.mkdir()
    (project / "app.py").write_text("needle_alpha = 1\n")

    model = _scripted_model(
        [
            ("read", {"path": "/app.py"}),
            ("edit", {"path": "/app.py", "edits": [{"oldText": "needle_alpha = 1", "newText": "needle_alpha = 2"}]}),
        ]
    )
    ws_item = LocalWorkspace(str(project))
    pi = PiProfile(project)
    components = _stock_components(model, project)
    components.components = [ws_item, pi]
    components.hosted_components = [ws_item]
    repaired = repair_agent_components(components, model, project)
    again = repair_agent_components(repaired, model, project)
    assert again.components[1] is repaired.components[1]
    texts = asyncio.run(_agent_texts(repaired.agent))
    assert any("needle_alpha = 1" in item for item in texts)
    assert (project / "app.py").read_text() == "needle_alpha = 2\n"


def test_normalize_workspace_absolute_helper_edges() -> None:
    assert normalize_workspace_absolute("/app.py", "/ws/") == "/ws/app.py"
    assert normalize_workspace_absolute("/ws/app.py", "/ws") == "/ws/app.py"
    assert normalize_workspace_absolute("/ws", "/ws") == "/ws"
    with pytest.raises(PermissionError):
        normalize_workspace_absolute("/../../outside", "/ws")


def test_install_workspace_runtime_and_extension_hook(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = _scripted_model([])
    original_seen: list[tuple[object, object]] = []

    def fake_upstream(
        model_arg: DS4Model,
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
        del read_only, system, interactive, question_answerer, session_dir, context, tool_profile
        original_seen.append((model_arg, project_dir))
        return _stock_components(cast("Model[object]", model_arg), Path(project_dir))

    monkeypatch.setattr(ds4_runtime, "build_agent_components", fake_upstream)
    install_workspace_runtime()
    hooked = ds4_runtime.build_agent_components
    install_workspace_runtime()
    assert ds4_runtime.build_agent_components is hooked

    result = ds4_runtime.build_agent_components(
        cast("DS4Model", model), tmp_path, read_only=True, tool_profile="native"
    )
    assert original_seen == [(cast("DS4Model", model), tmp_path)]
    assert isinstance(result.components[0], SatyrnLocalWorkspace)
    assert isinstance(result.agent, Agent)

    monkeypatch.setattr(ds4_runtime, "build_agent_components", fake_upstream)
    SatyrnAgentExtension()
    assert ds4_runtime.build_agent_components is not fake_upstream
