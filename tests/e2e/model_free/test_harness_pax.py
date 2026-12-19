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
from pydantic_ai.messages import ModelRequest
from pydantic_ai_pax.config.settings_store import SettingsStore

from satyrn_agent.cli import SatyrnAgentExtension
from satyrn_agent.config import DFlashMode, MTPMode, ThinkCloseMode
from satyrn_agent.dflash import DFlashStep
from tests.e2e.model_free._harness import Harness, native_for, native_for_dflash, native_for_mtp, open_harness
from tests.e2e.model_free._pax_terminal import running_pax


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


def _mutate_pax_controls(harness: Harness) -> tuple[str, str, str]:
    contributions = configure(harness)
    execute(contributions, "dflash", ["off"])
    execute(contributions, "mtp", ["off"])
    execute(contributions, "think-budget", ["99", "8"])
    controller = harness.wrappers[0].controller
    controller.state.recorder.committed(16, 10, replacement=False, discarded=6)
    return controller.status_text(), controller.mtp_status_text(), controller.set_think_budget()


def _assert_pax_controls(harness: Harness, expected: tuple[str, str, str]) -> None:
    controller = harness.wrappers[0].controller
    assert (controller.status_text(), controller.mtp_status_text(), controller.set_think_budget()) == expected


def test_same_conversation_host_adoption_retains_satyrn_controls_and_metrics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native = native_for_dflash("alpha beta")
    argv = ["--dflash", "on", "--drafter", "drafter.gguf", "--think-budget", "10"]
    with open_harness(tmp_path, native, argv, monkeypatch, interactive=True) as harness:
        expected = _mutate_pax_controls(harness)
        host_messages = [*harness.runtime.messages, ModelRequest.user_text_prompt("title publication")]

        asyncio.run(
            harness.runtime.adopt_host_conversation(harness.runtime.model.session.id, host_messages, reason="title")
        )

        _assert_pax_controls(harness, expected)


def test_foreground_host_fork_retains_satyrn_controls_and_metrics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native = native_for_dflash("alpha beta")
    argv = ["--dflash", "on", "--drafter", "drafter.gguf", "--think-budget", "10"]
    with open_harness(tmp_path, native, argv, monkeypatch, interactive=True) as harness:
        expected = _mutate_pax_controls(harness)

        asyncio.run(
            harness.runtime.adopt_host_conversation(
                "satyrn-pax-fork", harness.runtime.messages, reason="fork", fork_kind="full"
            )
        )

        assert harness.runtime.model.session.id == "satyrn-pax-fork"
        _assert_pax_controls(harness, expected)


_PAX_SITE_CUSTOMIZE = r"""
import json
import os
import threading
from pathlib import Path

import satyrn_agent
import satyrn_agent.cli
from ds4py.pax_plugin import DS4Plugin
from pydantic_ai_pax.commands import Command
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
    if os.environ.get("SATYRN_TEST_PAX_LIFECYCLE") == "1":
        _controllers.append(self.controller)
    record(
        "session",
        dflash=self.controller.status_text(),
        mtp=self.controller.mtp_status_text(),
        think=self.controller.set_think_budget(),
    )
    return session


SatyrnEngine.session = configured_session
_controllers = []
_seeded = False
_real_before = RuntimeController.before_identity_change
_real_after = RuntimeController.after_identity_change


def before_identity(self):
    record("before-identity")
    return _real_before(self)


def after_identity(self):
    global _seeded
    result = _real_after(self)
    if os.environ.get("SATYRN_TEST_PAX_LIFECYCLE") == "1" and not _seeded:
        self.state.recorder.committed(16, 10, replacement=False, discarded=6)
        self.state.mtp_recorder.committed(8, 4, replacement=False, discarded=4)
        _seeded = True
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
    if os.environ.get("SATYRN_TEST_PAX_LIFECYCLE") == "1":

        async def lifecycle(args):
            operation = args[0]
            conversation = self.host.conversation
            if operation == "fork-full":
                await conversation.fork()
            elif operation == "fork-truncated":
                await conversation.fork(message_count=int(args[1]))
            elif operation == "clear":
                await conversation.clear()
            elif operation == "resume":
                await conversation.resume(args[1])
            else:
                raise ValueError(operation)
            controller = _controllers[-1]
            record(
                "lifecycle",
                operation=operation,
                conversation_id=conversation.conversation_id,
                message_count=len(conversation.messages),
                dflash=controller.status_text(),
                mtp=controller.mtp_status_text(),
                think=controller.set_think_budget(),
            )
            return f"lifecycle {operation} {conversation.conversation_id}"

        commands = (
            *commands,
            Command(name="satyrn-test", description="Drive the real lifecycle for this test", handler=lifecycle),
        )
    record(
        "contributions",
        commands=[command.name for command in commands],
        status=[segment() for segment in self.get_status_segments()],
    )
    return commands


DS4Plugin.get_commands = get_commands
_real_turn_end = DS4Plugin.on_turn_end


async def turn_end(self, event):
    result = await _real_turn_end(self, event)
    if os.environ.get("SATYRN_TEST_PAX_LIFECYCLE") == "1":
        controller = _controllers[-1]
        record(
            "turn",
            conversation_id=self.host.conversation.conversation_id,
            message_count=len(self.host.conversation.messages),
            dflash=controller.status_text(),
            mtp=controller.mtp_status_text(),
            think=controller.set_think_budget(),
        )
    return result


DS4Plugin.on_turn_end = turn_end
_real_conversation_changed = DS4Plugin.on_conversation_changed


async def conversation_changed(self, event):
    result = await _real_conversation_changed(self, event)
    if os.environ.get("SATYRN_TEST_PAX_LIFECYCLE") == "1":
        record("conversation", operation=event.reason, fork_kind=event.fork_kind, title=event.title)
    return result


DS4Plugin.on_conversation_changed = conversation_changed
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
            "SATYRN_TEST_PAX_LIFECYCLE": "1",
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
        "--think-budget",
        "12",
        "--think-bias",
        "3.5",
        "--mtp",
        "off",
        "--reasoning-effort",
        "medium",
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
        "drafter_path": str(project / "project-drafter.gguf"),
        "draft_tokens": 7,
        "think_budget": {"max_tokens": 12, "bias": 3.5, "close": "bias", "until_first_write": False},
        "mtp": "off",
        "builtin_mtp_draft_tokens": 4,
        "mtp_p_min": 0.2,
        "reasoning_effort": "medium",
        "sampling": {"temperature": 0.8, "top_k": 40, "top_p": 0.9, "min_p": 0.2},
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
    assert [event["event"] for event in identity] == ["before-identity", "after-identity"]
    assert identity[1]["dflash"] == "dflash: on, accept 62.5% (10/16)"
    assert identity[1]["think"] == "think budget 12 tokens, bias 3.5, close bias, until first write off"
    conversation = [event for event in events if event["event"] == "conversation"]
    assert [(event["operation"], event["fork_kind"]) for event in conversation] == [("title", None)]
    turn = next(event for event in events if event["event"] == "turn")
    assert turn["dflash"] == "dflash: on, accept 28.2% (11/39)"
    assert turn["mtp"] == "mtp: off, accept 50.0% (4/8)"
    assert turn["think"] == "think budget 12 tokens, bias 3.5, close bias, until first write off"


def test_real_pax_child_uses_domain_defaults(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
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
        "--read-only",
    ]

    result = subprocess.run(command, cwd=project, env=env, capture_output=True, text=True, timeout=90, check=False)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "pax child answer" in result.stdout
    events = _child_events(events_path)
    opened = next(event for event in events if event["event"] == "open")
    assert opened["config"] == {
        "dflash": "auto",
        "drafter_path": "None",
        "draft_tokens": 0,
        "think_budget": None,
        "mtp": "auto",
        "builtin_mtp_draft_tokens": 0,
        "mtp_p_min": None,
        "reasoning_effort": None,
        "sampling": {"temperature": None, "top_k": None, "top_p": None, "min_p": None},
    }
    session = next(event for event in events if event["event"] == "session")
    assert session["dflash"] == "dflash: auto/off, accept — (0/0)"
    assert session["mtp"] == "mtp: auto/off, accept — (0/0)"
    assert session["think"] == "think budget off"
    contributions = next(event for event in events if event["event"] == "contributions")
    assert "dflash: auto/off, accept — (0/0)" in contributions["status"]
    assert not any(segment.startswith("mtp:") for segment in contributions["status"])


def test_real_pax_child_lifecycle_retains_controls_and_metrics(tmp_path: Path) -> None:
    """Title and fork keep Satyrn state; clear and resume restore the configured state."""
    project = tmp_path / "project"
    project.mkdir()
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
            "COLUMNS": "140",
            "DS4_PAX_HOME": str(home),
            "HOME": str(tmp_path),
            "LINES": "35",
            "PYTHONPATH": os.pathsep.join(pythonpath),
            "PYTHONUNBUFFERED": "1",
            "SATYRN_TEST_PAX_EVENTS": str(events_path),
            "SATYRN_TEST_PAX_LIFECYCLE": "1",
            "TERM": "xterm-256color",
            "XDG_CONFIG_HOME": str(home / "config"),
            "XDG_STATE_HOME": str(home / "state"),
        }
    )
    command = [
        str(Path(sys.executable).with_name("satyrn-agent")),
        "--ui",
        "pax",
        "--model",
        "custom.gguf",
        "--dflash",
        "on",
        "--drafter",
        "cli-drafter.gguf",
        "--think-budget",
        "12",
        "--mtp",
        "off",
        "--read-only",
    ]
    retained = {
        "dflash": "dflash: off, accept 62.5% (10/16)",
        "mtp": "mtp: auto/off, accept 50.0% (4/8)",
        "think": "think budget 99 tokens, bias 8.0, close bias, until first write off",
    }
    reset = {
        "dflash": "dflash: on, accept — (0/0)",
        "mtp": "mtp: off, accept — (0/0)",
        "think": "think budget 12 tokens, bias 2.0, close bias, until first write off",
    }

    with running_pax(command, cwd=project, env=env, artifact=tmp_path / "satyrn-lifecycle.raw") as terminal:
        terminal.expect("pydantic-ai-pax")
        terminal.expect("Plugin ds4:")
        terminal.expect("ds4:current")
        for control, marker in (
            ("/dflash off\r", retained["dflash"]),
            ("/mtp auto\r", retained["mtp"]),
            ("/think-budget 99 8\r", retained["think"]),
        ):
            start = len(terminal.transcript)
            terminal.send(control)
            done = terminal.expect(marker, after=start)
            terminal.expect_idle("ready", after=done)

        def lifecycle(operation: str) -> None:
            start = len(terminal.transcript)
            terminal.send(f"/satyrn-test {operation}\r")
            done = terminal.expect(f"lifecycle {operation.split(maxsplit=1)[0]}", after=start)
            terminal.expect_idle("ready", after=done)

        def prompt(text: str) -> None:
            start = len(terminal.transcript)
            terminal.send(f"{text}\r")
            answer = terminal.expect("pax child answer", after=start)
            terminal.expect_idle("ready", after=answer)

        lifecycle("fork-full")  # Empty full fork: adoption must not behave like clear.
        prompt("first")  # First save publishes title mid-turn.
        lifecycle("fork-full")  # Non-empty full fork keeps native transcript and controls.
        prompt("second")
        lifecycle("fork-truncated 2")
        prompt("third")
        saved = next(
            event for event in reversed(_child_events(events_path)) if event.get("operation") == "fork-truncated"
        )
        lifecycle("clear")
        lifecycle(f"resume {saved['conversation_id']}")
        terminal.send("/exit\r")
        terminal.expect("Goodbye.")
        assert terminal.wait_exit() == 0

    events = _child_events(events_path)
    lifecycle_events = [event for event in events if event["event"] == "lifecycle"]
    assert [event["operation"] for event in lifecycle_events] == [
        "fork-full",
        "fork-full",
        "fork-truncated",
        "clear",
        "resume",
    ]
    assert [event["message_count"] for event in lifecycle_events] == [0, 2, 2, 0, 4]
    for event in lifecycle_events[:3]:
        assert {key: event[key] for key in retained} == retained
    for event in lifecycle_events[3:]:
        assert {key: event[key] for key in reset} == reset

    turns = [event for event in events if event["event"] == "turn"]
    assert len(turns) == 3
    assert [event["message_count"] for event in turns] == [2, 4, 4]
    for event in turns:
        assert {key: event[key] for key in retained} == retained

    identity = [event for event in events if event["event"] in {"before-identity", "after-identity"}]
    assert [event["event"] for event in identity] == ["before-identity", "after-identity"] * 3
    after_identity = identity[1::2]
    assert after_identity[0]["dflash"] == "dflash: on, accept 62.5% (10/16)"
    assert after_identity[0]["think"] == reset["think"]
    for event in after_identity[1:]:
        assert event["dflash"] == reset["dflash"]
        assert event["think"] == reset["think"]
