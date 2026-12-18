from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest
from ds4py.agent_composition import PaxContributions
from ds4py.engine.decode import PlainStep
from pydantic_ai_pax.config.settings_store import SettingsStore

from satyrn_agent.cli import SatyrnAgentExtension
from satyrn_agent.config import DFlashMode, MTPMode, ThinkCloseMode
from satyrn_agent.dflash import DFlashStep
from tests.e2e.model_free._harness import Harness, native_for, native_for_dflash, native_for_mtp, open_harness


def configure(harness: Harness) -> PaxContributions:
    return harness.extension.configure_pax(cast("Any", object()), harness.runtime)


def execute(contributions: PaxContributions, name: str, args: list[str]) -> str:
    command = next(command for command in contributions.commands if command.name == name)
    return asyncio.run(command.run(args))


def test_pax_commands_drive_dflash_and_think_budget_controls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native = native_for_dflash("alpha beta")
    argv = ["--dflash", "on", "--drafter", "drafter.gguf", "--think-budget", "10"]
    with open_harness(tmp_path, native, argv, monkeypatch, interactive=True) as harness:
        contributions = configure(harness)

        assert {command.name for command in contributions.commands} >= {"dflash", "think-budget"}
        assert execute(contributions, "dflash", ["off"]) == "dflash: off, accept — (0/0)"
        controller = harness.wrappers[0].controller
        assert controller.state.requested is DFlashMode.OFF
        assert isinstance(controller.state.step, PlainStep)

        assert execute(contributions, "think-budget", ["close", "force"]) == (
            "think budget 10 tokens, bias 2.0, close force, until first write off"
        )
        setting = controller.think_hook.snapshot()
        assert setting is not None
        assert setting.close is ThinkCloseMode.FORCE


def test_pax_mtp_command_and_status_follow_controller_visibility(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bonsai = tmp_path / "bonsai"
    bonsai.mkdir()
    with open_harness(bonsai, native_for_mtp("alpha beta"), ["--mtp", "auto"], monkeypatch) as harness:
        contributions = configure(harness)

        assert contributions.status_segments[1]() == "mtp: auto/on, accept — (0/0)"
        assert execute(contributions, "mtp", ["off"]) == "mtp: off, accept — (0/0)"
        controller = harness.wrappers[0].controller
        assert controller.state.mtp_requested is MTPMode.OFF
        assert contributions.status_segments[1]() == "mtp: off, accept — (0/0)"

    qwen = tmp_path / "qwen"
    qwen.mkdir()
    with open_harness(qwen, native_for("answer"), ["--dflash", "off"], monkeypatch) as harness:
        contributions = configure(harness)

        assert isinstance(harness.wrappers[0].controller.state.step, PlainStep)
        assert contributions.status_segments[1]() == ""


def test_pax_dflash_status_reads_acceptance_metrics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native = native_for_dflash("alpha beta")
    with open_harness(
        tmp_path,
        native,
        ["--dflash", "on", "--drafter", "drafter.gguf"],
        monkeypatch,
    ) as harness:
        controller = harness.wrappers[0].controller
        assert isinstance(controller.state.step, DFlashStep)
        controller.state.recorder.committed(16, 10, replacement=False, discarded=6)
        contributions = configure(harness)

        assert contributions.status_segments[0]() == "dflash: on, accept 62.5% (10/16)"


def test_pax_hook_is_safe_before_controller_configuration() -> None:
    extension = SatyrnAgentExtension()

    contributions = extension.configure_pax(cast("Any", object()), cast("Any", object()))

    assert contributions.commands == ()
    assert contributions.status_segments == ()


_PAX_SITE_CUSTOMIZE = r"""
import json
import os
import threading
from pathlib import Path

import satyrn_agent
import satyrn_agent.cli
from ds4py.pax_plugin import DS4Plugin
from satyrn_agent.controller import RuntimeController
from satyrn_agent.engine import SatyrnEngine
from tests.e2e.model_free._harness import native_for_dflash

_events = Path(os.environ["SATYRN_TEST_PAX_EVENTS"])


def record(event, **fields):
    with _events.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"event": event, **fields}, default=str) + "\n")


_native = native_for_dflash("thought</think>pax child answer")
_native.config["has_reasoning_effort"] = True
_native.cancel_event = threading.Event()
_real_open = satyrn_agent.open


def open_fake(model="ds4flash.gguf", **kwargs):
    config = kwargs["config"]
    budget = config.think_budget
    record(
        "open",
        model=str(model),
        ctx=kwargs["ctx"],
        tokens=kwargs.get("tokens"),
        backend=kwargs["backend"],
        think=kwargs["think"],
        seed=kwargs["seed"],
        interactive=kwargs["interactive"],
        config={
            "dflash": config.dflash.value,
            "drafter_path": str(config.drafter_path),
            "draft_tokens": config.draft_tokens,
            "think_budget": None
            if budget is None
            else {
                "max_tokens": budget.max_tokens,
                "bias": budget.bias,
                "close": budget.close.value,
                "until_first_write": budget.until_first_write,
            },
            "mtp": config.mtp.value,
            "builtin_mtp_draft_tokens": config.builtin_mtp_draft_tokens,
            "mtp_p_min": config.mtp_p_min,
            "reasoning_effort": None if config.reasoning_effort is None else config.reasoning_effort.value,
            "sampling": {
                "temperature": config.sampling.temperature,
                "top_k": config.sampling.top_k,
                "top_p": config.sampling.top_p,
                "min_p": config.sampling.min_p,
            },
        },
    )
    return _real_open(model, native=_native, cancel=_native.cancel_event, **kwargs)


satyrn_agent.cli.open_satyrn = open_fake
_real_session = SatyrnEngine.session


def configured_session(self):
    session = _real_session(self)
    record(
        "session",
        dflash=self.controller.status_text(),
        mtp=self.controller.mtp_status_text(),
        think=self.controller.set_think_budget(),
    )
    return session


SatyrnEngine.session = configured_session
_real_before = RuntimeController.before_identity_change
_real_after = RuntimeController.after_identity_change


def before_identity(self):
    record("before-identity")
    return _real_before(self)


def after_identity(self):
    result = _real_after(self)
    record(
        "after-identity",
        dflash=self.status_text(),
        think=self.set_think_budget(),
    )
    return result


RuntimeController.before_identity_change = before_identity
RuntimeController.after_identity_change = after_identity
_real_get_commands = DS4Plugin.get_commands


def get_commands(self):
    commands = _real_get_commands(self)
    record(
        "contributions",
        commands=[command.name for command in commands],
        status=[segment() for segment in self.get_status_segments()],
    )
    return commands


DS4Plugin.get_commands = get_commands
"""


def _child_events(path: Path) -> list[dict[str, Any]]:
    assert path.is_file(), f"the Pax child recorded no events at {path}"
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_real_pax_child_composes_satyrn_and_registers_contributions(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text(
        """
[tool.satyrn]
dflash = "off"
drafter_path = "project-drafter.gguf"
draft_tokens = 7
think_budget = { max_tokens = 50, bias = 4.0 }
mtp = "auto"
builtin_mtp_draft_tokens = 4
mtp_p_min = 0.2
reasoning_effort = "xhigh"

[tool.satyrn.sampling]
temperature = 0.8
top_k = 40
top_p = 0.9
min_p = 0.2
"""
    )
    home = tmp_path / "pax-home"
    SettingsStore(home / "config" / "pydantic-ai-pax" / "config.db").set_workspace_trust(project, trusted=True)
    fake_modules = tmp_path / "fake-modules"
    fake_modules.mkdir()
    (fake_modules / "sitecustomize.py").write_text(_PAX_SITE_CUSTOMIZE)
    events_path = tmp_path / "pax-events.jsonl"
    repository = Path(__file__).resolve().parents[3]
    pythonpath = [str(fake_modules), str(repository)]
    existing = os.environ.get("PYTHONPATH")
    if existing is not None and existing != "":
        pythonpath.append(existing)
    env = os.environ.copy()
    env.update(
        {
            "DS4_PAX_HOME": str(home),
            "HOME": str(tmp_path),
            "PYTHONPATH": os.pathsep.join(pythonpath),
            "PYTHONUNBUFFERED": "1",
            "SATYRN_TEST_PAX_EVENTS": str(events_path),
            "XDG_CONFIG_HOME": str(home / "config"),
            "XDG_STATE_HOME": str(home / "state"),
        }
    )
    command = [
        str(Path(sys.executable).with_name("satyrn-agent")),
        "--ui",
        "pax",
        "--non-interactive",
        "--prompt",
        "hello",
        "--model",
        "custom.gguf",
        "--ctx",
        "65536",
        "--tokens",
        "123",
        "--metal",
        "--think",
        "high",
        "--seed",
        "0",
        "--dflash",
        "on",
        "--drafter",
        "cli-drafter.gguf",
        "--draft-tokens",
        "0",
        "--think-budget",
        "12",
        "--think-bias",
        "3.5",
        "--mtp",
        "off",
        "--builtin-mtp-draft-tokens",
        "0",
        "--mtp-p-min",
        "0",
        "--reasoning-effort",
        "medium",
        "--temp",
        "0",
        "--top-k",
        "0",
        "--top-p",
        "0",
        "--min-p",
        "0",
        "--read-only",
    ]

    result = subprocess.run(command, cwd=project, env=env, capture_output=True, text=True, timeout=90, check=False)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "pax child answer" in result.stdout
    events = _child_events(events_path)
    opened = next(event for event in events if event["event"] == "open")
    assert opened["model"] == "custom.gguf"
    assert opened["ctx"] == 65536
    assert opened["backend"] == "metal"
    assert opened["think"] == 1
    assert opened["seed"] == 0
    assert opened["interactive"] is False
    assert opened["config"] == {
        "dflash": "on",
        "drafter_path": str(project / "cli-drafter.gguf"),
        "draft_tokens": 0,
        "think_budget": {"max_tokens": 12, "bias": 3.5, "close": "bias", "until_first_write": False},
        "mtp": "off",
        "builtin_mtp_draft_tokens": 0,
        "mtp_p_min": 0.0,
        "reasoning_effort": "medium",
        "sampling": {"temperature": 0.0, "top_k": 0, "top_p": 0.0, "min_p": 0.0},
    }
    session = next(event for event in events if event["event"] == "session")
    assert session["dflash"] == "dflash: on, accept — (0/0)"
    assert session["mtp"] == "mtp: off, accept — (0/0)"
    assert session["think"] == "think budget 12 tokens, bias 3.5, close bias, until first write off"
    contributions = next(event for event in events if event["event"] == "contributions")
    assert {command for command in contributions["commands"]} >= {"dflash", "mtp", "think-budget"}
    assert "dflash: on, accept — (0/0)" in contributions["status"]
    assert "mtp: off, accept — (0/0)" in contributions["status"]
    identity = [event for event in events if event["event"] in {"before-identity", "after-identity"}]
    assert [event["event"] for event in identity[:2]] == ["before-identity", "after-identity"]
    assert identity[1]["dflash"] == "dflash: on, accept — (0/0)"
    assert identity[1]["think"] == "think budget 12 tokens, bias 3.5, close bias, until first write off"
