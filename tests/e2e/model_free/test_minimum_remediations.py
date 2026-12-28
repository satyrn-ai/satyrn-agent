from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from ds4py import Session

import pytest
from pydantic_ai_harness.guardrails import GuardrailResult, ToolCallInfo, ToolGuardrail

from satyrn_agent.capabilities.minimum_remediations import (
    MINIMUM_PROMPT,
    SHELL_TIMEOUT_SECONDS,
    guard_minimum_remediations,
    is_local_http_probe,
    is_server_start,
    minimum_remediation_capabilities,
)
from satyrn_agent.cli import SatyrnAgentExtension
from tests.e2e.model_free._harness import native_for, open_harness


def _call(tool: str, args: dict[str, object]) -> ToolCallInfo:
    return ToolCallInfo(name=tool, args=args, tool_call_id="call-1")


@pytest.mark.parametrize(
    "command",
    [
        "uvicorn app:app --reload",
        "uv run python app.py",
        "python -m http.server",
        "uv run python -m uvicorn app:app",
        "uv run uvicorn app:app",
        "nohup uvicorn app:app >/tmp/s.log 2>&1 &",
        "uvicorn app:app &",
        ".venv/bin/python app.py &",
        "nohup uv run python app.py & echo $!",
        "uv run --frozen python app.py",
        "fastapi dev app.py",
        "flask run",
        "npm start",
    ],
)
def test_server_start_detection_matches_mellum_cases(command: str) -> None:
    assert is_server_start(command)


@pytest.mark.parametrize(
    "command",
    [
        'uv run python -c "import uvicorn"',
        "pip show uvicorn",
        "grep uvicorn app.py",
        "uv run python -m pytest tests",
        "cat app.py",
        "",
    ],
)
def test_server_start_detection_ignores_naming_and_tests(command: str) -> None:
    assert not is_server_start(command)


@pytest.mark.parametrize(
    "command",
    [
        "curl http://localhost:8000/complaints",
        "curl -s 127.0.0.1:8001/health",
        "curl http://0.0.0.0:8000/",
        "wget -qO- http://localhost:5000",
        "http GET localhost:8000/board",
        "curl -X POST http://[::1]:8000/complaints",
        "nohup curl localhost:8000 &",
    ],
)
def test_loopback_probe_detection_matches_mellum_cases(command: str) -> None:
    assert is_local_http_probe(command)


@pytest.mark.parametrize(
    "command",
    [
        "curl https://pypi.org/simple/starlette/",
        "echo 'curl http://localhost:8000'",
        "grep localhost app.py",
        "cat notes_about_localhost.txt",
        "",
    ],
)
def test_loopback_probe_detection_ignores_reads_and_remote_fetches(command: str) -> None:
    assert not is_local_http_probe(command)


def test_guard_blocks_server_start_with_in_process_advice() -> None:
    verdict = guard_minimum_remediations(_call("run_command", {"command": "nohup uvicorn app:app &"}))

    assert isinstance(verdict, GuardrailResult)
    assert verdict.action == "block"
    assert verdict.message is not None
    assert "TestClient" in verdict.message
    assert "live server" in verdict.message


def test_guard_blocks_loopback_probe_and_start_command() -> None:
    probe = guard_minimum_remediations(_call("bash", {"command": "curl -s 127.0.0.1:8001/complaints"}))
    background = guard_minimum_remediations(_call("start_command", {"command": "uv run uvicorn app:app"}))

    assert probe.action == "block"
    assert probe.message is not None and "curl a local server" in probe.message
    assert background.action == "block"


@pytest.mark.parametrize(
    ("tool", "command"),
    [
        ("run_command", "uv run python -m pytest -q"),
        ("bash", "grep uvicorn app.py"),
        ("run_command", "curl https://pypi.org/simple/"),
    ],
)
def test_guard_allows_tests_reads_and_remote_fetches(tool: str, command: str) -> None:
    verdict = guard_minimum_remediations(_call(tool, {"command": command, "timeout": 10}))

    assert verdict.action == "allow"


def test_guard_ignores_non_shell_tools() -> None:
    verdict = guard_minimum_remediations(_call("read_file", {"path": "app.py"}))

    assert verdict.action == "allow"


def test_guard_clamps_the_explicit_shell_timeout_without_changing_the_default() -> None:
    missing = guard_minimum_remediations(_call("run_command", {"command": "pytest"}))
    small = guard_minimum_remediations(_call("run_command", {"command": "pytest", "timeout": 10}))
    large = guard_minimum_remediations(_call("bash", {"command": "pytest", "timeout": 600}))

    assert missing.action == "allow"
    assert small.action == "allow"
    assert large.action == "replace"
    assert large.replacement == {"command": "pytest", "timeout": SHELL_TIMEOUT_SECONDS}


def test_minimum_remediation_capabilities_include_prompt_and_guard() -> None:
    capabilities = minimum_remediation_capabilities()

    assert any(isinstance(item, ToolGuardrail) for item in capabilities)
    assert "spec driven paradigm" in MINIMUM_PROMPT
    assert any(type(item).__name__ == "ModelInstructions" for item in capabilities)


def test_cli_arm_is_off_by_default_and_installs_capabilities_when_selected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with open_harness(tmp_path, native_for("answer"), ["--dflash", "off", "--nothink"], monkeypatch) as plain:
        plain_components = plain.runtime.components.components
        assert not any(isinstance(item, ToolGuardrail) for item in plain_components)

    with open_harness(
        tmp_path,
        native_for("answer"),
        ["--dflash", "off", "--nothink", "--remediations", "minimum"],
        monkeypatch,
    ) as arm:
        components = arm.runtime.components.components
        assert any(isinstance(item, ToolGuardrail) for item in components)
        assert any(type(item).__name__ == "ModelInstructions" for item in components)
        assert any(isinstance(item, ToolGuardrail) for item in arm.runtime.components.hosted_components)


def test_remediation_option_rejects_unknown_arm(tmp_path: Path) -> None:
    from ds4py import agent_cli

    extension = SatyrnAgentExtension()
    with pytest.raises(SystemExit):
        agent_cli.parser(extension).parse_args(["--remediations", "unknown"])


def test_prompt_sequence_runs_in_one_minimum_arm_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    import satyrn_agent
    from satyrn_agent.cli import main
    from tests.e2e.model_free._harness import native_for_rounds

    native = native_for_rounds("first answer", "second answer")
    opened: list[object] = []

    def open_engine(model: str | Path = "ds4flash.gguf", **kwargs: Any) -> satyrn_agent.SatyrnEngine:
        opened.append(model)
        return satyrn_agent.open(model, native=native, **kwargs)

    extension = SatyrnAgentExtension(open_engine=open_engine)
    monkeypatch.setenv("DS4PY_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    prompts = tmp_path / "prompts.json"
    prompts.write_text(json.dumps(["one", "two"]), encoding="utf-8")

    assert (
        main(
            [
                "--non-interactive",
                "--prompt-sequence-file",
                str(prompts),
                "--dflash",
                "off",
                "--nothink",
                "--remediations",
                "minimum",
            ],
            extension=extension,
        )
        == 0
    )
    assert len(opened) == 1


def test_prompt_sequence_cli_rejects_invalid_combinations(tmp_path: Path) -> None:
    from ds4py import agent_cli

    from satyrn_agent.cli import SatyrnAgentExtension, _run_stock_sequence

    extension = SatyrnAgentExtension()
    prompts = tmp_path / "prompts.json"
    prompts.write_text("[]", encoding="utf-8")
    parse = agent_cli.parser(extension).parse_args

    interactive = parse(["--prompt-sequence-file", str(prompts)])
    import_error = pytest.raises(Exception, match="requires --non-interactive")
    with import_error:
        _run_stock_sequence(interactive, extension=extension, project_dir=tmp_path)

    pax = parse(["--non-interactive", "--ui", "pax", "--prompt-sequence-file", str(prompts)])
    with pytest.raises(Exception, match="not supported with --ui pax"):
        _run_stock_sequence(pax, extension=extension, project_dir=tmp_path)

    combined = parse(["--non-interactive", "--prompt-sequence-file", str(prompts), "--prompt", "hi"])
    with pytest.raises(Exception, match="cannot be combined"):
        _run_stock_sequence(combined, extension=extension, project_dir=tmp_path)


def test_runtime_inputs_disable_context_and_skills(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pydantic_ai_harness import RepoContext, Skills

    with open_harness(
        tmp_path,
        native_for("answer"),
        ["--dflash", "off", "--nothink", "--no-context-files", "--no-skills"],
        monkeypatch,
    ) as arm:
        components = arm.runtime.components.components
        assert not any(isinstance(item, RepoContext) for item in components)
        assert not any(isinstance(item, Skills) for item in components)


def test_runtime_inputs_load_explicit_skill_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pydantic_ai_harness import Skills

    skills = tmp_path / "skills"
    skills.mkdir()
    with open_harness(
        tmp_path,
        native_for("answer"),
        ["--dflash", "off", "--nothink", "--no-skills", "--skill", "skills"],
        monkeypatch,
    ) as arm:
        components = arm.runtime.components.components
        assert sum(isinstance(item, Skills) for item in components) == 1


def test_runtime_inputs_load_project_capability_extension(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    extension = tmp_path / "extension.py"
    extension.write_text(
        "from pydantic_ai.capabilities import ModelInstructions\n"
        "def capabilities(project_dir):\n"
        "    return [ModelInstructions(instructions={'*': str(project_dir)}, id='project_extension')]\n"
    )
    with open_harness(
        tmp_path,
        native_for("answer"),
        ["--dflash", "off", "--nothink", "--extension", "extension.py"],
        monkeypatch,
    ) as arm:
        components = arm.runtime.components.components
        assert any(getattr(item, "id", None) == "project_extension" for item in components)
        assert any(
            getattr(item, "id", None) == "project_extension" for item in arm.runtime.components.hosted_components
        )


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("missing.py", "does not exist"),
        ("../outside.py", "leaves the project"),
        ("/tmp/absolute.py", "must be relative"),
    ],
)
def test_runtime_input_rejects_invalid_extension_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    value: str,
    message: str,
) -> None:
    from satyrn_agent.errors import ConfigurationError

    with (
        pytest.raises(ConfigurationError, match=message),
        open_harness(
            tmp_path,
            native_for("answer"),
            ["--dflash", "off", "--nothink", "--extension", value],
            monkeypatch,
        ),
    ):
        pass


def test_runtime_input_rejects_invalid_skill_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from satyrn_agent.errors import ConfigurationError

    file_path = tmp_path / "skill.txt"
    file_path.write_text("not a directory")
    with (
        pytest.raises(ConfigurationError, match="must be a directory"),
        open_harness(
            tmp_path,
            native_for("answer"),
            ["--dflash", "off", "--nothink", "--skill", "skill.txt"],
            monkeypatch,
        ),
    ):
        pass


def test_runtime_input_rejects_invalid_extension_modules(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from satyrn_agent.errors import ConfigurationError

    cases = [
        ("missing_function.py", "must define capabilities", "pass\n"),
        ("bad_return.py", "must return a sequence", "def capabilities(project_dir):\n    return 1\n"),
        ("bad_item.py", "must return capabilities", "def capabilities(project_dir):\n    return [1]\n"),
        ("raises.py", "failed to load", "raise RuntimeError('boom')\n"),
        ("factory_raises.py", "failed to load", "def capabilities(project_dir):\n    raise RuntimeError('boom')\n"),
    ]
    for name, message, content in cases:
        path = tmp_path / name
        path.write_text(content)
        with (
            pytest.raises(ConfigurationError, match=message),
            open_harness(
                tmp_path,
                native_for("answer"),
                ["--dflash", "off", "--nothink", "--extension", name],
                monkeypatch,
            ),
        ):
            pass


def test_runtime_input_rejects_non_python_extension(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from satyrn_agent.errors import ConfigurationError

    (tmp_path / "extension.txt").write_text("pass\n")
    with (
        pytest.raises(ConfigurationError, match="must be a Python file"),
        open_harness(
            tmp_path,
            native_for("answer"),
            ["--dflash", "off", "--nothink", "--extension", "extension.txt"],
            monkeypatch,
        ),
    ):
        pass


def test_runtime_input_rejects_extension_without_loader(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from satyrn_agent.capabilities import minimum_remediations
    from satyrn_agent.errors import ConfigurationError

    (tmp_path / "extension.py").write_text("pass\n")
    monkeypatch.setattr(minimum_remediations.importlib.util, "spec_from_file_location", lambda *args: None)
    with (
        pytest.raises(ConfigurationError, match="cannot be loaded"),
        open_harness(
            tmp_path,
            native_for("answer"),
            ["--dflash", "off", "--nothink", "--extension", "extension.py"],
            monkeypatch,
        ),
    ):
        pass


def test_minimum_guard_emits_block_and_replace_events() -> None:
    from satyrn_agent.capabilities.minimum_remediations import minimum_remediation_capabilities

    class SessionStub:
        def __init__(self) -> None:
            self.events: list[tuple[str, dict[str, object]]] = []

        def emit(self, kind: str, **payload: object) -> None:
            self.events.append((kind, payload))

    session = SessionStub()
    capabilities = minimum_remediation_capabilities(cast("Session", session))
    capability = next(item for item in capabilities if isinstance(item, ToolGuardrail))
    guard = cast("Callable[[ToolCallInfo], GuardrailResult]", capability.guard)
    blocked = guard(_call("run_command", {"command": "uvicorn app:app"}))
    replaced = guard(_call("run_command", {"command": "pytest", "timeout": 600}))
    allowed = guard(_call("bash", {"command": "pytest", "timeout": 10}))

    assert blocked.action == "block"
    assert replaced.action == "replace"
    assert allowed.action == "allow"
    assert [kind for kind, _ in session.events] == ["guardrail_block", "guardrail_replace"]
    assert session.events[0][1]["tool"] == "run_command"
    assert session.events[1][1]["fields"] == ["timeout"]


def _event_logs(root: Path) -> list[dict[str, object]]:
    import json

    records: list[dict[str, object]] = []
    for path in sorted(root.glob("home/sessions/*/events.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            records.append(cast("dict[str, object]", json.loads(line)))
    return records


def test_runtime_emits_configuration_and_capability_events(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with open_harness(
        tmp_path,
        native_for("answer"),
        [
            "--dflash",
            "off",
            "--nothink",
            "--no-context-files",
            "--no-skills",
            "--remediations",
            "minimum",
        ],
        monkeypatch,
    ):
        pass
    records = _event_logs(tmp_path)
    configuration = [
        cast("dict[str, object]", record["payload"])
        for record in records
        if record["kind"] == "configuration_effective"
    ]
    assert configuration == [
        {
            "remediations": "minimum",
            "context_files": False,
            "skills": False,
            "skill_paths": [],
            "extension_paths": [],
        }
    ]
    capabilities = [
        cast("dict[str, object]", record["payload"]) for record in records if record["kind"] == "capability_registered"
    ]
    assert any(item["capability"] == "minimum_remediations" for item in capabilities)
    assert any(item["capability"] == "minimum_remediations_guard" for item in capabilities)
    assert not any(item["capability"] == "RepoContext" for item in capabilities)
    assert not any(item["capability"] == "skills" for item in capabilities)


def test_plain_runtime_emits_none_configuration_and_registered_capabilities(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with open_harness(
        tmp_path,
        native_for("answer"),
        ["--dflash", "off", "--nothink"],
        monkeypatch,
    ):
        pass
    records = _event_logs(tmp_path)
    configuration = [
        cast("dict[str, object]", record["payload"])
        for record in records
        if record["kind"] == "configuration_effective"
    ]
    assert configuration == [
        {
            "remediations": "none",
            "context_files": True,
            "skills": True,
            "skill_paths": [],
            "extension_paths": [],
        }
    ]
    capabilities = [
        cast("dict[str, object]", record["payload"]) for record in records if record["kind"] == "capability_registered"
    ]
    assert any(item["capability"] == "RepoContext" for item in capabilities)
    assert any(item["capability"] == "skills" for item in capabilities)
    assert not any(item["capability"] == "minimum_remediations_guard" for item in capabilities)


def test_minimum_guard_replacement_event_marks_timeout_intervention() -> None:
    from satyrn_agent.capabilities.minimum_remediations import minimum_remediation_capabilities

    class SessionStub:
        def __init__(self) -> None:
            self.events: list[tuple[str, dict[str, object]]] = []

        def emit(self, kind: str, **payload: object) -> None:
            self.events.append((kind, payload))

    session = SessionStub()
    capabilities = minimum_remediation_capabilities(cast("Session", session))
    capability = next(item for item in capabilities if isinstance(item, ToolGuardrail))
    guard = cast("Callable[[ToolCallInfo], GuardrailResult]", capability.guard)
    guard(_call("run_command", {"command": "pytest", "timeout": 600}))
    assert session.events[0][1]["intervention"] == "timeout_replace"


def test_extension_compose_capabilities_applies_inputs_and_emits_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ds4py import agent_cli
    from pydantic_ai_harness import RepoContext, Skills

    with open_harness(
        tmp_path,
        native_for("answer"),
        ["--dflash", "off", "--nothink"],
        monkeypatch,
    ) as harness:
        extension = harness.extension
        args = agent_cli.parser(extension).parse_args(
            [
                "--dflash",
                "off",
                "--nothink",
                "--no-context-files",
                "--no-skills",
                "--remediations",
                "minimum",
            ]
        )
        extension.resolve_extension_config(args, tmp_path)
        result = extension.compose_capabilities(
            harness.runtime.model,
            tmp_path,
            harness.runtime.components,
        )
        assert not any(isinstance(item, RepoContext) for item in result.components)
        assert not any(isinstance(item, Skills) for item in result.components)
        assert any(isinstance(item, ToolGuardrail) for item in result.components)
    records = _event_logs(tmp_path)
    assert any(
        record["kind"] == "configuration_effective"
        and cast("dict[str, object]", record["payload"])["remediations"] == "minimum"
        for record in records
    )
    assert any(
        record["kind"] == "capability_registered"
        and cast("dict[str, object]", record["payload"])["capability"] == "minimum_remediations_guard"
        for record in records
    )


def test_runtime_inputs_prepend_system_prefix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with open_harness(
        tmp_path,
        native_for("answer"),
        ["--dflash", "off", "--nothink", "--system-prefix", "ROLE SENTENCE."],
        monkeypatch,
    ) as arm:
        assert arm.runtime.components.instructions.startswith("ROLE SENTENCE.\n\n")


def test_set_runtime_inputs_is_noop_when_capability_seam_exists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from satyrn_agent.capabilities import minimum_remediations

    monkeypatch.setattr(minimum_remediations, "_supports_capability_hook", lambda: True)
    minimum_remediations.set_runtime_inputs(minimum_remediations.RuntimeInputs(minimum_remediations=True))


def test_extension_compose_capabilities_defaults_without_resolved_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with open_harness(
        tmp_path,
        native_for("answer"),
        ["--dflash", "off", "--nothink"],
        monkeypatch,
    ) as harness:
        harness.extension._runtime_inputs = None
        result = harness.extension.compose_capabilities(
            harness.runtime.model,
            tmp_path,
            harness.runtime.components,
        )
        assert result.instructions == harness.runtime.components.instructions
