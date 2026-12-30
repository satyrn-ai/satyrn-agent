from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any, cast

import pytest
from ds4py import agent_cli
from pydantic_ai.exceptions import OutputRetriesExceeded

from satyrn_agent.capabilities.acceptance import (
    ACCEPTANCE_CHECK_TIMEOUT_SECONDS,
    GOAL_OUTPUT_RETRIES,
    VERIFICATION_MAX_ATTEMPTS,
    AcceptanceStep,
    _AcceptanceGoalVerifier,
    _GoalRunState,
    _PromptState,
    acceptance_capabilities,
    acceptance_command_sha256,
    acceptance_configuration,
    load_acceptance_manifest,
    validate_acceptance_steps,
)
from satyrn_agent.capabilities.minimum_remediations import RuntimeInputs
from satyrn_agent.cli import SatyrnAgentExtension, main
from satyrn_agent.errors import ConfigurationError
from tests.e2e.model_free._harness import (
    native_for_rounds,
    open_harness,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _marker_command(marker: str) -> tuple[str, ...]:
    return (
        "{python}",
        "-c",
        f"import pathlib; pathlib.Path({marker!r}).write_text('ran')",
    )


def _fails_once_command(counter: str) -> tuple[str, ...]:
    code = (
        "import pathlib, sys; "
        f"p = pathlib.Path({counter!r}); "
        "n = int(p.read_text()) if p.exists() else 0; "
        "p.write_text(str(n + 1)); "
        "sys.exit(0 if n >= 1 else 1)"
    )
    return ("{python}", "-c", code)


def _always_fails_command() -> tuple[str, ...]:
    return ("{python}", "-c", "import sys; sys.exit(1)")


def _always_passes_command() -> tuple[str, ...]:
    return ("{python}", "-c", "pass")


def _manifest(
    workspace: Path,
    manifest_path: Path,
    steps: list[tuple[str, tuple[str, ...]]],
) -> tuple[Path, str]:
    entries: list[dict[str, object]] = []
    for relative, command in steps:
        path = workspace / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# {relative}\n", encoding="utf-8")
        entries.append(
            {
                "file": relative,
                "sha256": _sha256(path),
                "command": list(command),
            }
        )
    content = (
        json.dumps(
            {"schema_version": 1, "steps": entries},
            indent=2,
        )
        + "\n"
    ).encode()
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_bytes(content)
    return manifest_path, hashlib.sha256(content).hexdigest()


def _manifest_args(
    manifest_path: Path,
    digest: str,
    *,
    goal: bool = True,
    require_verification: bool = False,
) -> list[str]:
    args = [
        "--acceptance-manifest",
        str(manifest_path),
        "--acceptance-manifest-sha256",
        digest,
    ]
    if goal:
        args.append("--acceptance-goal")
    if require_verification:
        args.append("--require-verification")
    return args


def _base_args(extra: list[str]) -> list[str]:
    return [
        "--dflash",
        "off",
        "--nothink",
        "--no-context-files",
        "--no-skills",
        *extra,
    ]


def _resolve_inputs(project: Path, argv: list[str]) -> RuntimeInputs:
    extension = SatyrnAgentExtension()
    args = agent_cli.parser(extension).parse_args(argv)
    extension.resolve_extension_config(args, project)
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


_GOAL_EVENT_KINDS = frozenset({"acceptance_check", "goal_accepted", "goal_rejected", "goal_exhausted"})


def _goal_events(root: Path) -> list[tuple[str, int | None]]:
    return [
        (
            cast("str", record["kind"]),
            cast("int | None", cast("dict[str, object]", record["payload"]).get("prompt_index")),
        )
        for record in _event_logs(root)
        if record["kind"] in _GOAL_EVENT_KINDS
    ]


def _prompts(workspace: Path, prompts: tuple[str, ...]) -> Path:
    path = workspace / "prompts.json"
    path.write_text(json.dumps(list(prompts)) + "\n", encoding="utf-8")
    return path


def test_ordered_acceptance_uses_only_the_active_prompt_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    manifest, digest = _manifest(
        workspace,
        tmp_path / "acceptance-manifest.json",
        [
            ("acceptance/step1.py", _marker_command("step1.ran")),
            ("acceptance/step2.py", _marker_command("step2.ran")),
        ],
    )
    prompts = _prompts(workspace, ("first prompt", "second prompt"))
    argv = _base_args(
        [
            "--prompt-sequence-file",
            str(prompts),
            *_manifest_args(manifest, digest),
        ]
    )
    with open_harness(workspace, native_for_rounds("one", "two"), argv, monkeypatch) as harness:
        first = asyncio.run(harness.runtime.run("first prompt"))
        assert str(first.output) == "one"
        assert (workspace / "step1.ran").is_file()
        assert not (workspace / "step2.ran").exists()
        assert _goal_events(workspace) == [
            ("acceptance_check", 1),
            ("goal_accepted", 1),
        ]

        second = asyncio.run(harness.runtime.run("second prompt"))
        assert str(second.output) == "two"
        assert (workspace / "step2.ran").is_file()
        assert _goal_events(workspace) == [
            ("acceptance_check", 1),
            ("goal_accepted", 1),
            ("acceptance_check", 2),
            ("goal_accepted", 2),
        ]
    checks = _events(workspace, "acceptance_check")
    assert [check["passed"] for check in checks] == [True, True]
    assert [check["prompt_index"] for check in checks] == [1, 2]
    configuration = _events(workspace, "configuration_effective")[0]
    assert configuration["acceptance_verification"] == {
        "require_verification": False,
        "acceptance_goal": True,
        "verification_max_attempts": VERIFICATION_MAX_ATTEMPTS,
        "goal_output_retries": GOAL_OUTPUT_RETRIES,
        "acceptance_manifest_sha256": digest,
        "acceptance_steps": [
            {
                "file": "acceptance/step1.py",
                "sha256": _sha256(workspace / "acceptance/step1.py"),
                "command_sha256": acceptance_command_sha256(_marker_command("step1.ran")),
            },
            {
                "file": "acceptance/step2.py",
                "sha256": _sha256(workspace / "acceptance/step2.py"),
                "command_sha256": acceptance_command_sha256(_marker_command("step2.ran")),
            },
        ],
        "acceptance_timeout_seconds": ACCEPTANCE_CHECK_TIMEOUT_SECONDS,
    }


def test_ordered_acceptance_rejects_then_accepts_after_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    manifest, digest = _manifest(
        workspace,
        tmp_path / "acceptance-manifest.json",
        [("acceptance/step1.py", _fails_once_command("count1"))],
    )
    prompts = _prompts(workspace, ("first prompt",))
    argv = _base_args(
        [
            "--prompt-sequence-file",
            str(prompts),
            *_manifest_args(manifest, digest),
        ]
    )
    with open_harness(workspace, native_for_rounds("first", "second"), argv, monkeypatch) as harness:
        result = asyncio.run(harness.runtime.run("first prompt"))
    assert str(result.output) == "second"
    assert (workspace / "count1").read_text() == "2"
    assert _goal_events(workspace) == [
        ("acceptance_check", 1),
        ("goal_rejected", 1),
        ("acceptance_check", 1),
        ("goal_accepted", 1),
    ]
    checks = _events(workspace, "acceptance_check")
    assert [check["passed"] for check in checks] == [False, True]


def test_ordered_acceptance_exhaustion_stops_the_sequence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import satyrn_agent

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    manifest, digest = _manifest(
        workspace,
        tmp_path / "acceptance-manifest.json",
        [
            ("acceptance/step1.py", _always_fails_command()),
            ("acceptance/step2.py", _marker_command("step2.ran")),
        ],
    )
    prompts = _prompts(workspace, ("first prompt", "second prompt"))
    native = native_for_rounds("first", "second", "third")

    def open_engine(model: str | Path = "ds4flash.gguf", **kwargs: Any) -> satyrn_agent.SatyrnEngine:
        return satyrn_agent.open(model, native=native, **kwargs)

    monkeypatch.setenv("DS4PY_HOME", str(workspace / "home"))
    monkeypatch.chdir(workspace)
    extension = SatyrnAgentExtension(open_engine=open_engine)
    assert (
        main(
            [
                "--non-interactive",
                "--prompt-sequence-file",
                str(prompts),
                *_base_args(_manifest_args(manifest, digest)),
            ],
            extension=extension,
        )
        == 1
    )
    assert not (workspace / "step2.ran").exists()
    assert _goal_events(workspace) == [
        ("acceptance_check", 1),
        ("goal_rejected", 1),
        ("acceptance_check", 1),
        ("goal_rejected", 1),
        ("acceptance_check", 1),
        ("goal_rejected", 1),
        ("goal_exhausted", 1),
    ]
    assert _events(workspace, "goal_exhausted") == [{"rejections": 3, "prompt_index": 1}]


def test_ordered_acceptance_records_refusal_exhaustion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    manifest, digest = _manifest(
        workspace,
        tmp_path / "acceptance-manifest.json",
        [("acceptance/step1.py", _always_fails_command())],
    )
    prompts = _prompts(workspace, ("first prompt",))
    argv = _base_args(
        [
            "--prompt-sequence-file",
            str(prompts),
            *_manifest_args(manifest, digest, require_verification=True),
        ]
    )
    with (
        open_harness(
            workspace,
            native_for_rounds(
                "I cannot complete this request.",
                "I cannot complete this request.",
                "I cannot complete this request.",
            ),
            argv,
            monkeypatch,
        ) as harness,
        pytest.raises(OutputRetriesExceeded),
    ):
        asyncio.run(harness.runtime.run("first prompt"))
    assert _goal_events(workspace) == [
        ("acceptance_check", 1),
        ("goal_rejected", 1),
        ("acceptance_check", 1),
        ("goal_rejected", 1),
        ("acceptance_check", 1),
        ("goal_rejected", 1),
        ("goal_exhausted", 1),
    ]


def test_ordered_acceptance_digest_tamper_rejects_without_running_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    manifest, digest = _manifest(
        workspace,
        tmp_path / "acceptance-manifest.json",
        [("acceptance/step1.py", _marker_command("step1.ran"))],
    )
    (workspace / "acceptance/step1.py").write_text("# changed\n", encoding="utf-8")
    prompts = _prompts(workspace, ("first prompt",))
    argv = _base_args(
        [
            "--prompt-sequence-file",
            str(prompts),
            *_manifest_args(manifest, digest),
        ]
    )
    with (
        open_harness(workspace, native_for_rounds("first", "second", "third"), argv, monkeypatch) as harness,
        pytest.raises(OutputRetriesExceeded),
    ):
        asyncio.run(harness.runtime.run("first prompt"))
    assert not (workspace / "step1.ran").exists()
    checks = _events(workspace, "acceptance_check")
    assert checks
    assert all(check["digest_ok"] is False for check in checks)
    assert all(check["prompt_index"] == 1 for check in checks)
    rejected = _events(workspace, "goal_rejected")
    assert rejected
    assert all("approved digest" in cast("str", item["reason"]) for item in rejected)
    assert _events(workspace, "goal_accepted") == []


def test_ordered_acceptance_does_not_use_a_later_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    manifest, digest = _manifest(
        workspace,
        tmp_path / "acceptance-manifest.json",
        [
            ("acceptance/step1.py", _always_fails_command()),
            ("acceptance/step2.py", _marker_command("step2.ran")),
        ],
    )
    prompts = _prompts(workspace, ("first prompt", "second prompt"))
    argv = _base_args(
        [
            "--prompt-sequence-file",
            str(prompts),
            *_manifest_args(manifest, digest),
        ]
    )
    with (
        open_harness(workspace, native_for_rounds("first", "second", "third"), argv, monkeypatch) as harness,
        pytest.raises(OutputRetriesExceeded),
    ):
        asyncio.run(harness.runtime.run("first prompt"))
    assert not (workspace / "step2.ran").exists()
    assert all(item["prompt_index"] == 1 for item in _events(workspace, "acceptance_check"))
    assert _events(workspace, "goal_accepted") == []


def test_ordered_acceptance_never_reuses_the_previous_prompt_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    manifest, digest = _manifest(
        workspace,
        tmp_path / "acceptance-manifest.json",
        [
            ("acceptance/step1.py", _marker_command("step1.ran")),
            ("acceptance/step2.py", _always_fails_command()),
        ],
    )
    prompts = _prompts(workspace, ("first prompt", "second prompt"))
    argv = _base_args(
        [
            "--prompt-sequence-file",
            str(prompts),
            *_manifest_args(manifest, digest),
        ]
    )
    with open_harness(
        workspace,
        native_for_rounds("one", "two", "three", "four"),
        argv,
        monkeypatch,
    ) as harness:

        async def scenario() -> None:
            result = await harness.runtime.run("first prompt")
            assert str(result.output) == "one"
            with pytest.raises(OutputRetriesExceeded):
                await harness.runtime.run("second prompt")

        asyncio.run(scenario())
    assert (workspace / "step1.ran").is_file()
    assert _goal_events(workspace) == [
        ("acceptance_check", 1),
        ("goal_accepted", 1),
        ("acceptance_check", 2),
        ("goal_rejected", 2),
        ("acceptance_check", 2),
        ("goal_rejected", 2),
        ("acceptance_check", 2),
        ("goal_rejected", 2),
        ("goal_exhausted", 2),
    ]


def test_manifest_declaration_without_policy_leaves_default_components(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    manifest, digest = _manifest(
        workspace,
        tmp_path / "acceptance-manifest.json",
        [("acceptance/step1.py", _always_passes_command())],
    )
    prompts = _prompts(workspace, ("first prompt",))
    argv = _base_args(
        [
            "--prompt-sequence-file",
            str(prompts),
            *_manifest_args(manifest, digest, goal=False),
        ]
    )
    with open_harness(workspace, native_for_rounds("one"), argv, monkeypatch) as harness:
        identifiers = [
            getattr(item, "id", None) or type(item).__name__ for item in harness.runtime.components.components
        ]
        assert "acceptance_goal" not in identifiers
        assert "require_verification" not in identifiers
    configuration = _events(workspace, "configuration_effective")[0]
    assert "acceptance_verification" not in configuration


def test_manifest_declaration_rejects_invalid_cli_values(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    step = workspace / "acceptance/step1.py"
    step.parent.mkdir(parents=True)
    step.write_text("# step\n")
    manifest, digest = _manifest(
        workspace,
        tmp_path / "acceptance-manifest.json",
        [("acceptance/step1.py", _always_passes_command())],
    )
    prompts = _prompts(workspace, ("first prompt", "second prompt"))

    with pytest.raises(ConfigurationError, match="must not be combined"):
        _resolve_inputs(
            workspace,
            _base_args(
                [
                    *_manifest_args(manifest, digest),
                    "--acceptance-file",
                    "acceptance/step1.py",
                    "--acceptance-sha256",
                    "a" * 64,
                    "--acceptance-command={python}",
                ]
            ),
        )
    with pytest.raises(ConfigurationError, match="both --acceptance-manifest"):
        _resolve_inputs(
            workspace,
            _base_args(["--acceptance-manifest", str(manifest)]),
        )
    with pytest.raises(ConfigurationError, match="both --acceptance-manifest"):
        _resolve_inputs(
            workspace,
            _base_args(["--acceptance-manifest-sha256", digest]),
        )
    with pytest.raises(ConfigurationError, match="approved digest"):
        _resolve_inputs(
            workspace,
            _base_args([*_manifest_args(manifest, "a" * 64)]),
        )
    with pytest.raises(ConfigurationError, match="--acceptance-manifest-sha256"):
        _resolve_inputs(
            workspace,
            _base_args([*_manifest_args(manifest, "not-a-digest")]),
        )
    with pytest.raises(ConfigurationError, match="relative to the project"):
        _resolve_inputs(
            workspace,
            _base_args(
                [
                    "--acceptance-goal",
                    "--acceptance-file",
                    str(step),
                    "--acceptance-sha256",
                    "a" * 64,
                    "--acceptance-command={python}",
                ]
            ),
        )
    with pytest.raises(ConfigurationError, match="empty token"):
        _resolve_inputs(
            workspace,
            _base_args(
                [
                    "--acceptance-goal",
                    "--acceptance-file",
                    "acceptance/step1.py",
                    "--acceptance-sha256",
                    "a" * 64,
                    "--acceptance-command={python}",
                    "--acceptance-command=",
                ]
            ),
        )
    with pytest.raises(ConfigurationError, match="one step per prompt"):
        _resolve_inputs(
            workspace,
            _base_args(
                [
                    "--prompt-sequence-file",
                    str(prompts),
                    *_manifest_args(manifest, digest),
                ]
            ),
        )


def test_manifest_declaration_rejects_missing_and_malformed_files(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    missing = tmp_path / "missing-manifest.json"
    with pytest.raises(ConfigurationError, match="does not exist"):
        _resolve_inputs(
            workspace,
            _base_args(_manifest_args(missing, "a" * 64)),
        )

    step = workspace / "acceptance/step1.py"
    step.parent.mkdir(parents=True)
    step.write_text("# step\n")
    (workspace / "acceptance/step2.py").write_text("# step 2\n")
    step_sha = _sha256(step)
    manifest = tmp_path / "bad-manifest.json"
    manifest.write_text("{not json\n", encoding="utf-8")
    bad_digest = _sha256(manifest)
    with pytest.raises(ConfigurationError, match="not valid JSON"):
        _resolve_inputs(
            workspace,
            _base_args(_manifest_args(manifest, bad_digest)),
        )

    def reject(document: object, message: str) -> None:
        content = (json.dumps(document) + "\n").encode()
        manifest.write_bytes(content)
        with pytest.raises(ConfigurationError, match=message):
            _resolve_inputs(
                workspace,
                _base_args(_manifest_args(manifest, hashlib.sha256(content).hexdigest())),
            )

    reject({"schema_version": 2, "steps": []}, "schema_version")
    reject({"schema_version": 1, "steps": [], "extra": True}, "schema_version and steps")
    reject({"schema_version": 1, "steps": []}, "must not be empty")
    reject(
        {
            "schema_version": 1,
            "steps": [
                {
                    "file": "acceptance/step1.py",
                    "sha256": step_sha,
                    "command": ["{python}", "-c", "pass"],
                    "extra": "x",
                }
            ],
        },
        "step fields",
    )
    reject(
        {
            "schema_version": 1,
            "steps": [
                {
                    "file": "acceptance/step1.py",
                    "sha256": "not-a-digest",
                    "command": ["{python}", "-c", "pass"],
                }
            ],
        },
        "step sha256",
    )
    reject(
        {
            "schema_version": 1,
            "steps": [
                {
                    "file": "../outside.py",
                    "sha256": step_sha,
                    "command": ["{python}", "-c", "pass"],
                }
            ],
        },
        "step file",
    )
    reject(
        {
            "schema_version": 1,
            "steps": [
                {
                    "file": "acceptance/missing.py",
                    "sha256": step_sha,
                    "command": ["{python}", "-c", "pass"],
                }
            ],
        },
        "step file does not exist",
    )
    reject(
        {
            "schema_version": 1,
            "steps": [
                {
                    "file": "acceptance/step1.py",
                    "sha256": step_sha,
                    "command": ["python", "-c", "pass"],
                }
            ],
        },
        r"\{python\}",
    )
    reject(
        {
            "schema_version": 1,
            "steps": [
                {
                    "file": "acceptance/step1.py",
                    "sha256": step_sha,
                    "command": ["{python}", ""],
                }
            ],
        },
        "empty token",
    )
    reject([], "JSON object")
    reject({"schema_version": 1, "steps": "not-a-list"}, "must be a list")
    reject({"schema_version": 1, "steps": ["not-an-object"]}, "JSON object")
    reject(
        {
            "schema_version": 1,
            "steps": [{"file": 1, "sha256": step_sha, "command": ["{python}"]}],
        },
        "non-empty string",
    )
    reject(
        {
            "schema_version": 1,
            "steps": [{"file": "acceptance/step1.py", "sha256": 1, "command": ["{python}"]}],
        },
        "step sha256",
    )
    reject(
        {
            "schema_version": 1,
            "steps": [{"file": "acceptance/step1.py", "sha256": step_sha, "command": "pass"}],
        },
        "list of strings",
    )
    reject(
        {
            "schema_version": 1,
            "steps": [{"file": "acceptance/step1.py", "sha256": step_sha, "command": [1]}],
        },
        "list of strings",
    )
    reject(
        {
            "schema_version": 1,
            "steps": [{"file": "/absolute.py", "sha256": step_sha, "command": ["{python}"]}],
        },
        "step file",
    )
    reject(
        {
            "schema_version": 1,
            "steps": [{"file": "", "sha256": step_sha, "command": ["{python}"]}],
        },
        "step file",
    )
    reject(
        {
            "schema_version": 1,
            "steps": [{"file": "acceptance/step1.py", "sha256": step_sha, "command": []}],
        },
        "must not be empty",
    )
    reject(
        {
            "schema_version": 1,
            "steps": [
                {
                    "file": "acceptance/step1.py",
                    "sha256": step_sha,
                    "command": ["{python}", "-c", "pass"],
                },
                {
                    "file": "acceptance/step1.py",
                    "sha256": step_sha,
                    "command": ["{python}", "-c", "pass"],
                },
            ],
        },
        "distinct files",
    )
    reject(
        {
            "schema_version": 1,
            "steps": [
                {
                    "file": "acceptance/step1.py",
                    "sha256": step_sha,
                    "command": ["{python}", "-c", "pass"],
                },
                {
                    "file": "acceptance/step2.py",
                    "sha256": step_sha,
                    "command": ["{python}", "-c", "pass"],
                },
            ],
        },
        "distinct commands",
    )


def test_load_acceptance_manifest_returns_steps(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    manifest, digest = _manifest(
        workspace,
        tmp_path / "acceptance-manifest.json",
        [
            ("acceptance/step1.py", ("{python}", "-c", "pass  # step 1")),
            ("acceptance/step2.py", ("{python}", "-c", "pass  # step 2")),
        ],
    )
    steps = load_acceptance_manifest(
        manifest,
        approved_sha256=digest,
        project_dir=workspace,
        expected_steps=2,
    )
    assert [step.file for step in steps] == [
        "acceptance/step1.py",
        "acceptance/step2.py",
    ]
    assert all(isinstance(step, AcceptanceStep) for step in steps)


def test_acceptance_configuration_keeps_single_shape(tmp_path: Path) -> None:
    inputs = RuntimeInputs(
        require_verification=True,
        acceptance_goal=False,
        acceptance_file="acceptance/step1.py",
        acceptance_sha256="a" * 64,
        acceptance_command=("{python}", "-c", "pass"),
    )
    block = acceptance_configuration(inputs)
    assert block["acceptance_file"] == "acceptance/step1.py"
    assert "acceptance_steps" not in block
    assert "acceptance_manifest_sha256" not in block


def test_acceptance_configuration_ordered_requires_manifest_digest() -> None:
    inputs = RuntimeInputs(
        acceptance_goal=True,
        acceptance_steps=(AcceptanceStep("acceptance/step1.py", "a" * 64, ("{python}",)),),
    )
    with pytest.raises(ConfigurationError, match="manifest digest"):
        acceptance_configuration(inputs)
    with pytest.raises(ConfigurationError, match="--acceptance-manifest-sha256"):
        acceptance_capabilities(None, Path(), inputs)


def test_acceptance_capabilities_reject_invalid_ordered_inputs(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "acceptance").mkdir()
    step_file = workspace / "acceptance/step1.py"
    step_file.write_text("# step\n")
    step = AcceptanceStep("acceptance/step1.py", _sha256(step_file), ("{python}", "-c", "pass"))
    assert acceptance_capabilities(None, workspace, RuntimeInputs()) == ()
    with pytest.raises(ConfigurationError, match="requires acceptance steps"):
        validate_acceptance_steps(workspace, (), "a" * 64)
    with pytest.raises(ConfigurationError, match="--acceptance-manifest-sha256"):
        validate_acceptance_steps(workspace, (step,), "bad")
    with pytest.raises(ConfigurationError, match="distinct files"):
        validate_acceptance_steps(workspace, (step, step), "a" * 64)
    (workspace / "acceptance/step2.py").write_text("# step 2\n")
    with pytest.raises(ConfigurationError, match="distinct files"):
        validate_acceptance_steps(
            workspace,
            (step, step.__class__(step.file, step.sha256, ("{python}", "-c", "other"))),
            "a" * 64,
        )
    with pytest.raises(ConfigurationError, match="distinct commands"):
        validate_acceptance_steps(
            workspace,
            (
                step,
                AcceptanceStep("acceptance/step2.py", _sha256(workspace / "acceptance/step2.py"), step.command),
            ),
            "a" * 64,
        )
    with pytest.raises(ConfigurationError, match="must not combine"):
        acceptance_capabilities(
            None,
            workspace,
            RuntimeInputs(
                acceptance_goal=True,
                acceptance_file="acceptance/step1.py",
                acceptance_sha256=step.sha256,
                acceptance_command=step.command,
                acceptance_manifest_sha256="a" * 64,
                acceptance_steps=(step,),
            ),
        )


def test_load_acceptance_manifest_rejects_bad_digest_and_binds_steps(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    manifest, digest = _manifest(
        workspace,
        tmp_path / "acceptance-manifest.json",
        [("acceptance/step1.py", _always_passes_command())],
    )
    with pytest.raises(ConfigurationError, match="--acceptance-manifest-sha256"):
        load_acceptance_manifest(manifest, approved_sha256=None, project_dir=workspace)
    with pytest.raises(ConfigurationError, match="--acceptance-manifest-sha256"):
        load_acceptance_manifest(manifest, approved_sha256="bad", project_dir=workspace)
    assert (
        load_acceptance_manifest(manifest, approved_sha256=digest, project_dir=workspace)[0].file
        == "acceptance/step1.py"
    )


def test_ordered_acceptance_rejects_a_prompt_without_a_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    manifest, digest = _manifest(
        workspace,
        tmp_path / "acceptance-manifest.json",
        [("acceptance/step1.py", _always_passes_command())],
    )
    prompts = _prompts(workspace, ("first prompt",))
    argv = _base_args(
        [
            "--prompt-sequence-file",
            str(prompts),
            *_manifest_args(manifest, digest),
        ]
    )
    with open_harness(workspace, native_for_rounds("one", "two"), argv, monkeypatch) as harness:
        asyncio.run(harness.runtime.run("first prompt"))
        with pytest.raises(ConfigurationError, match="no step"):
            asyncio.run(harness.runtime.run("second prompt"))


def test_manifest_relative_path_and_single_prompt_count(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    _manifest(
        workspace,
        workspace / "local-manifest.json",
        [("acceptance/step1.py", _always_passes_command())],
    )
    digest = _sha256(workspace / "local-manifest.json")
    assert (
        _resolve_inputs(
            workspace,
            _base_args(
                [
                    "--prompt",
                    "one prompt",
                    *_manifest_args(workspace / "local-manifest.json", digest),
                ]
            ),
        ).acceptance_steps
        != ()
    )
    # A relative manifest path resolves against the project directory.
    args = _base_args(
        [
            "--prompt",
            "one prompt",
            "--acceptance-manifest",
            "local-manifest.json",
            "--acceptance-manifest-sha256",
            digest,
            "--acceptance-goal",
        ]
    )
    inputs = _resolve_inputs(workspace, args)
    assert inputs.acceptance_manifest_sha256 == digest
    assert inputs.acceptance_steps[0].file == "acceptance/step1.py"


def test_goal_verifier_refuses_missing_prompt_or_declaration(tmp_path: Path) -> None:
    step = AcceptanceStep("acceptance/step1.py", "a" * 64, ("{python}", "-c", "pass"))
    missing_prompt = _AcceptanceGoalVerifier(
        session=None,
        project_dir=tmp_path,
        acceptance_file=None,
        acceptance_sha256=None,
        acceptance_command=(),
        steps=None,
        prompt_state=_PromptState(),
        state=_GoalRunState(),
    )
    with pytest.raises(ConfigurationError, match="before a prompt"):
        missing_prompt._active_declaration()
    missing_prompt.prompt_state.index = 1
    with pytest.raises(ConfigurationError, match="requires an acceptance declaration"):
        missing_prompt._active_declaration()
    extra_prompt = _AcceptanceGoalVerifier(
        session=None,
        project_dir=tmp_path,
        acceptance_file=None,
        acceptance_sha256=None,
        acceptance_command=(),
        steps=(step,),
        prompt_state=_PromptState(index=2),
        state=_GoalRunState(),
    )
    with pytest.raises(ConfigurationError, match="has no step"):
        extra_prompt._active_declaration()
