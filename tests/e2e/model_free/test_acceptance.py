from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from typing import cast

import pytest
from ds4py import agent_cli
from ds4py._native.fake import FAKE_EOS
from ds4py._native.fake_chat import tokenize_rendered
from pydantic_ai.exceptions import UnexpectedModelBehavior

from satyrn_agent.capabilities import acceptance
from satyrn_agent.capabilities.acceptance import (
    ACCEPTANCE_CHECK_TIMEOUT_SECONDS,
    GOAL_OUTPUT_RETRIES,
    VERIFICATION_MAX_ATTEMPTS,
    run_acceptance_check,
)
from satyrn_agent.capabilities.minimum_remediations import RuntimeInputs
from satyrn_agent.cli import SatyrnAgentExtension
from satyrn_agent.errors import ConfigurationError
from tests.e2e.model_free._harness import (
    native_for,
    native_for_rounds,
    open_harness,
)


def _acceptance_file(tmp_path: Path, content: str = "def test_ok():\n    assert True\n") -> tuple[str, str]:
    relative = "acceptance/test_acceptance.py"
    path = tmp_path / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return relative, hashlib.sha256(path.read_bytes()).hexdigest()


def _declaration_args(file: str, sha256: str, command: tuple[str, ...] = ("{python}", "-c", "pass")) -> list[str]:
    args = ["--acceptance-file", file, "--acceptance-sha256", sha256]
    for token in command:
        args.append(f"--acceptance-command={token}")
    return args


def _resolve_inputs(tmp_path: Path, argv: list[str]) -> RuntimeInputs:
    extension = SatyrnAgentExtension()
    args = agent_cli.parser(extension).parse_args(argv)
    extension.resolve_extension_config(args, tmp_path)
    assert isinstance(extension._runtime_inputs, RuntimeInputs)
    return extension._runtime_inputs


def _event_logs(root: Path) -> list[dict[str, object]]:
    return [
        cast("dict[str, object]", json.loads(line))
        for path in sorted(root.glob("home/sessions/*/events.jsonl"))
        for line in path.read_text(encoding="utf-8").splitlines()
    ]


def _events(root: Path, kind: str) -> list[dict[str, object]]:
    return [cast("dict[str, object]", record["payload"]) for record in _event_logs(root) if record["kind"] == kind]


def test_acceptance_policy_is_off_by_default(tmp_path: Path) -> None:
    inputs = _resolve_inputs(tmp_path, [])
    assert inputs.require_verification is False
    assert inputs.acceptance_goal is False
    assert inputs.acceptance_file is None
    assert inputs.acceptance_sha256 is None
    assert inputs.acceptance_command == ()


def test_policy_flag_without_declaration_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="--acceptance-file"):
        _resolve_inputs(tmp_path, ["--require-verification"])
    with pytest.raises(ConfigurationError, match="--acceptance-file"):
        _resolve_inputs(tmp_path, ["--acceptance-goal"])


@pytest.mark.parametrize(
    ("file", "sha256", "command", "message"),
    [
        ("missing.py", "a" * 64, ("{python}", "-c", "pass"), "does not exist"),
        ("../outside.py", "a" * 64, ("{python}", "-c", "pass"), "leaves the project"),
        ("acceptance/test_acceptance.py", "not-a-digest", ("{python}", "-c", "pass"), "--acceptance-sha256"),
        ("acceptance/test_acceptance.py", "a" * 64, (), "--acceptance-command"),
        ("acceptance/test_acceptance.py", "a" * 64, ("python", "-c", "pass"), "{python}"),
    ],
)
def test_acceptance_declaration_rejects_invalid_values(
    tmp_path: Path,
    file: str,
    sha256: str,
    command: tuple[str, ...],
    message: str,
) -> None:
    _acceptance_file(tmp_path)
    args = ["--acceptance-goal", "--acceptance-file", file, "--acceptance-sha256", sha256]
    for token in command:
        args.append(f"--acceptance-command={token}")
    with pytest.raises(ConfigurationError, match=message):
        _resolve_inputs(tmp_path, args)


def test_gate_registers_capabilities_and_reports_runtime_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    file, sha256 = _acceptance_file(tmp_path)
    args = [
        "--dflash",
        "off",
        "--nothink",
        "--no-context-files",
        "--no-skills",
        "--require-verification",
        "--acceptance-goal",
        *_declaration_args(file, sha256),
    ]
    with open_harness(tmp_path, native_for("answer"), args, monkeypatch) as harness:
        components = harness.runtime.components.components
        identifiers = [getattr(item, "id", None) or type(item).__name__ for item in components]
        assert "require_verification" in identifiers
        assert "acceptance_goal" in identifiers
        assert harness.runtime.components.agent._max_output_retries == GOAL_OUTPUT_RETRIES
    configuration = _events(tmp_path, "configuration_effective")[0]
    assert configuration["acceptance_verification"] == {
        "require_verification": True,
        "acceptance_goal": True,
        "verification_max_attempts": VERIFICATION_MAX_ATTEMPTS,
        "goal_output_retries": GOAL_OUTPUT_RETRIES,
        "acceptance_file": file,
        "acceptance_sha256": sha256,
        "acceptance_command_sha256": acceptance.acceptance_command_sha256(("{python}", "-c", "pass")),
        "acceptance_timeout_seconds": ACCEPTANCE_CHECK_TIMEOUT_SECONDS,
    }
    registered = [
        cast("dict[str, object]", record["payload"])["capability"]
        for record in _event_logs(tmp_path)
        if record["kind"] == "capability_registered"
    ]
    assert "require_verification" in registered
    assert "acceptance_goal" in registered


def test_declaration_without_policy_leaves_default_components(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    file, sha256 = _acceptance_file(tmp_path)
    args = [
        "--dflash",
        "off",
        "--nothink",
        "--no-context-files",
        "--no-skills",
        *_declaration_args(file, sha256),
    ]
    with open_harness(tmp_path, native_for("answer"), args, monkeypatch) as harness:
        identifiers = [
            getattr(item, "id", None) or type(item).__name__ for item in harness.runtime.components.components
        ]
        assert "require_verification" not in identifiers
        assert "acceptance_goal" not in identifiers
        assert harness.runtime.components.agent._max_output_retries == 1
    configuration = _events(tmp_path, "configuration_effective")[0]
    assert "acceptance_verification" not in configuration


def test_goal_accepts_a_passing_acceptance_check(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    file, sha256 = _acceptance_file(tmp_path)
    args = [
        "--dflash",
        "off",
        "--nothink",
        "--no-context-files",
        "--no-skills",
        "--acceptance-goal",
        *_declaration_args(file, sha256),
    ]
    with open_harness(tmp_path, native_for("answer"), args, monkeypatch) as harness:
        asyncio.run(harness.runtime.run("task"))
    checks = _events(tmp_path, "acceptance_check")
    assert len(checks) == 1
    assert checks[0]["passed"] is True
    assert checks[0]["exit_code"] == 0
    assert checks[0]["digest_ok"] is True
    assert checks[0]["approved_sha256"] == sha256
    assert checks[0]["acceptance_sha256_before"] == sha256
    assert checks[0]["acceptance_sha256_after"] == sha256
    assert checks[0]["timed_out"] is False
    assert len(_events(tmp_path, "goal_accepted")) == 1
    assert _events(tmp_path, "goal_rejected") == []


def test_goal_rejects_then_accepts_after_acceptance_passes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    file, sha256 = _acceptance_file(tmp_path)
    counter = "count"
    code = (
        "import pathlib, sys; p=pathlib.Path('count'); "
        "n=int(p.read_text()) if p.exists() else 0; "
        "p.write_text(str(n+1)); sys.exit(0 if n >= 1 else 1)"
    )
    args = [
        "--dflash",
        "off",
        "--nothink",
        "--no-context-files",
        "--no-skills",
        "--acceptance-goal",
        *_declaration_args(file, sha256, ("{python}", "-c", code)),
    ]
    with open_harness(tmp_path, native_for_rounds("first answer", "second answer"), args, monkeypatch) as harness:
        result = asyncio.run(harness.runtime.run("task"))
    assert "second answer" in str(result.output)
    assert (tmp_path / counter).read_text() == "2"
    checks = _events(tmp_path, "acceptance_check")
    assert [item["passed"] for item in checks] == [False, True]
    assert len(_events(tmp_path, "goal_rejected")) == 1
    assert len(_events(tmp_path, "goal_accepted")) == 1


def test_goal_exhaustion_emits_events_and_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    file, sha256 = _acceptance_file(tmp_path)
    args = [
        "--dflash",
        "off",
        "--nothink",
        "--no-context-files",
        "--no-skills",
        "--acceptance-goal",
        *_declaration_args(file, sha256, ("{python}", "-c", "import sys; sys.exit(1)")),
    ]
    with (
        open_harness(
            tmp_path,
            native_for_rounds("first", "second", "third", "fourth"),
            args,
            monkeypatch,
        ) as harness,
        pytest.raises(Exception, match=r"retr|Goal|output|limit"),
    ):
        asyncio.run(harness.runtime.run("task"))
    assert len(_events(tmp_path, "goal_accepted")) == 0
    assert len(_events(tmp_path, "goal_rejected")) >= 1
    assert len(_events(tmp_path, "goal_exhausted")) == 1


def test_goal_rejection_then_unrelated_model_fault_is_not_exhaustion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    file, sha256 = _acceptance_file(tmp_path)
    calls = 0

    async def fake_check(*args: object, **kwargs: object) -> tuple[bool, str, dict[str, object]]:
        nonlocal calls
        del args, kwargs
        calls += 1
        if calls == 1:
            return (
                False,
                "not complete",
                {
                    "passed": False,
                    "exit_code": 1,
                    "timed_out": False,
                    "approved_sha256": sha256,
                    "acceptance_sha256_before": sha256,
                    "acceptance_sha256_after": sha256,
                    "digest_ok": True,
                    "duration_seconds": 0.01,
                },
            )
        raise UnexpectedModelBehavior("unrelated model fault")

    monkeypatch.setattr(acceptance, "run_acceptance_check", fake_check)
    args = [
        "--dflash",
        "off",
        "--nothink",
        "--no-context-files",
        "--no-skills",
        "--acceptance-goal",
        *_declaration_args(file, sha256),
    ]
    with (
        open_harness(tmp_path, native_for_rounds("first", "second"), args, monkeypatch) as harness,
        pytest.raises(UnexpectedModelBehavior, match="unrelated model fault"),
    ):
        asyncio.run(harness.runtime.run("task"))
    assert len(_events(tmp_path, "goal_rejected")) == 1
    assert _events(tmp_path, "goal_exhausted") == []


def test_acceptance_timeout_fails_and_records_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    file, sha256 = _acceptance_file(tmp_path)
    monkeypatch.setattr(acceptance, "ACCEPTANCE_CHECK_TIMEOUT_SECONDS", 0.1)
    args = [
        "--dflash",
        "off",
        "--nothink",
        "--no-context-files",
        "--no-skills",
        "--acceptance-goal",
        *_declaration_args(file, sha256, ("{python}", "-c", "import time; time.sleep(2)")),
    ]
    with (
        open_harness(tmp_path, native_for_rounds("first", "second", "third"), args, monkeypatch) as harness,
        pytest.raises(Exception, match=r"retr|Goal|output|limit"),
    ):
        asyncio.run(harness.runtime.run("task"))
    checks = _events(tmp_path, "acceptance_check")
    assert checks
    assert all(item["timed_out"] is True for item in checks)
    assert all(item["passed"] is False for item in checks)


def test_acceptance_check_bounds_time_and_rejects_digest_change(tmp_path: Path) -> None:
    file, sha256 = _acceptance_file(tmp_path)
    passed, gap, event = asyncio.run(
        run_acceptance_check(
            tmp_path,
            acceptance_file=file,
            acceptance_sha256=sha256,
            acceptance_command=("{python}", "-c", "import time; time.sleep(2)"),
            timeout_seconds=0.1,
        )
    )
    assert passed is False
    assert "did not finish" in gap
    assert event["timed_out"] is True
    assert event["exit_code"] is None
    assert event["approved_sha256"] == sha256
    assert event["acceptance_sha256_before"] == sha256
    assert event["acceptance_sha256_after"] == sha256

    changed = hashlib.sha256(b"changed").hexdigest()
    passed, gap, event = asyncio.run(
        run_acceptance_check(
            tmp_path,
            acceptance_file=file,
            acceptance_sha256=changed,
            acceptance_command=("{python}", "-c", "pass"),
        )
    )
    assert passed is False
    assert "approved digest" in gap
    assert event["digest_ok"] is False
    assert event["approved_sha256"] == changed
    assert event["acceptance_sha256_before"] == sha256
    assert event["acceptance_sha256_after"] == sha256

    rewrite = f"import pathlib; pathlib.Path({file!r}).write_text('changed')"
    passed, gap, event = asyncio.run(
        run_acceptance_check(
            tmp_path,
            acceptance_file=file,
            acceptance_sha256=sha256,
            acceptance_command=("{python}", "-c", rewrite),
        )
    )
    assert passed is False
    assert "changed during" in gap
    assert event["digest_ok"] is False
    assert event["approved_sha256"] == sha256
    assert event["acceptance_sha256_before"] == sha256
    assert event["acceptance_sha256_after"] == hashlib.sha256(b"changed").hexdigest()


def test_require_verification_emits_redirect_and_unverified_events(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    file, sha256 = _acceptance_file(tmp_path)
    call = (
        "<tool_call><function=write_file>"
        "<parameter=path>note.txt</parameter>"
        "<parameter=content>hello</parameter>"
        "</function></tool_call>"
    )
    script = [
        *tokenize_rendered(call),
        FAKE_EOS,
        *tokenize_rendered("first finish"),
        FAKE_EOS,
        *tokenize_rendered("second finish"),
        FAKE_EOS,
    ]
    args = [
        "--dflash",
        "off",
        "--nothink",
        "--no-context-files",
        "--no-skills",
        "--require-verification",
        *_declaration_args(file, sha256),
    ]
    with open_harness(tmp_path, native_for(script), args, monkeypatch) as harness:
        asyncio.run(harness.runtime.run("task"))
    redirects = _events(tmp_path, "verification_redirect")
    assert len(redirects) == 1
    assert redirects[0]["attempt"] == 1
    assert redirects[0]["max_attempts"] == VERIFICATION_MAX_ATTEMPTS
    unverified = _events(tmp_path, "completion_unverified")
    assert len(unverified) == 1
    assert unverified[0]["attempts"] == 1
