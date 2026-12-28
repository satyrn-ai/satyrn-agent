from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from ds4py import agent_cli
from ds4py._native.fake import FAKE_EOS
from ds4py._native.fake_chat import tokenize_rendered
from pydantic_ai.messages import ToolReturnPart

from satyrn_agent.capabilities.minimum_remediations import RuntimeInputs
from satyrn_agent.capabilities.tool_allowlist import ToolAllowlist
from satyrn_agent.cli import SatyrnAgentExtension
from satyrn_agent.errors import ConfigurationError
from tests.e2e.model_free._harness import native_for, open_harness, scripted_tool_exchange


def _resolve_inputs(tmp_path: Path, argv: list[str]) -> RuntimeInputs:
    extension = SatyrnAgentExtension()
    args = agent_cli.parser(extension).parse_args(argv)
    extension.resolve_extension_config(args, tmp_path)
    assert isinstance(extension._runtime_inputs, RuntimeInputs)
    return extension._runtime_inputs


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("", "non-empty"),
        ("read_file,", "non-empty"),
        ("read_file,read_file", "must not repeat"),
    ],
)
def test_tool_allowlist_rejects_invalid_values(tmp_path: Path, value: str, message: str) -> None:
    with pytest.raises(ConfigurationError, match=message):
        _resolve_inputs(tmp_path, ["--tool-allowlist", value])


def test_tool_allowlist_parses_named_tools_and_defaults_to_none(tmp_path: Path) -> None:
    allowed = _resolve_inputs(tmp_path, ["--tool-allowlist", "read_file, run_command"])
    default = _resolve_inputs(tmp_path, [])

    assert allowed.tool_allowlist == ("read_file", "run_command")
    assert default.tool_allowlist is None


def test_tool_allowlist_emits_configuration_and_capability_events(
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
            "--tool-allowlist",
            "read_file,write_file,edit_file,run_command",
        ],
        monkeypatch,
    ) as harness:
        components = harness.runtime.components.components
        assert any(isinstance(item, ToolAllowlist) for item in components)

    events = [
        json.loads(line)
        for path in tmp_path.glob("home/sessions/*/events.jsonl")
        for line in path.read_text().splitlines()
    ]
    configuration = next(record["payload"] for record in events if record["kind"] == "configuration_effective")
    assert configuration == {
        "remediations": "none",
        "context_files": False,
        "skills": False,
        "skill_paths": [],
        "extension_paths": [],
        "tool_allowlist": ["read_file", "write_file", "edit_file", "run_command"],
    }
    capabilities = [record["payload"] for record in events if record["kind"] == "capability_registered"]
    assert any(item["capability"] == "tool_allowlist" for item in capabilities)


def test_tool_allowlist_keeps_allowed_tool_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "README.md").write_text("Satyrn harness marker")
    with open_harness(
        tmp_path,
        native_for(scripted_tool_exchange()),
        [
            "--dflash",
            "off",
            "--nothink",
            "--no-context-files",
            "--no-skills",
            "--tool-allowlist",
            "read_file,write_file,edit_file,run_command",
        ],
        monkeypatch,
    ) as harness:
        result = asyncio.run(harness.runtime.run("Read the README"))

    parts = [part for message in result.all_messages() for part in message.parts]
    assert any(isinstance(part, ToolReturnPart) and "Satyrn harness marker" in str(part.content) for part in parts)


def test_tool_allowlist_hides_an_unlisted_tool(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "app.py").write_text("print('app')\n")
    script = [
        *tokenize_rendered(
            "<tool_call><function=search_files><parameter=pattern>*.py</parameter></function></tool_call>"
        ),
        FAKE_EOS,
        *tokenize_rendered("done"),
        FAKE_EOS,
    ]
    with open_harness(
        tmp_path,
        native_for(script),
        [
            "--dflash",
            "off",
            "--nothink",
            "--no-context-files",
            "--no-skills",
            "--tool-allowlist",
            "read_file,write_file,edit_file,run_command",
        ],
        monkeypatch,
    ) as harness:
        events = []
        harness.runtime.on_event(events.append, kinds={"agent_event"})
        result = asyncio.run(harness.runtime.run("Search the workspace"))

    parts = [part for message in result.all_messages() for part in message.parts]
    returns = [part for part in parts if isinstance(part, ToolReturnPart) and part.tool_name == "search_files"]
    assert len(returns) == 1
    assert "Unknown tool name" in str(returns[0].content)
    assert "Available tools: 'edit_file', 'read_file', 'run_command', 'write_file'" in str(returns[0].content)
    assert any(isinstance(part, ToolReturnPart) for part in parts)
    assert events
