from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest

from tests.e2e.live._mellum_bakeoff import (
    CASES,
    Command,
    Evidence,
    Grade,
    Key,
    Record,
    Snapshot,
    ToolCall,
    Verification,
    grade,
    schedule,
    snapshot,
    summarize,
)


@pytest.mark.parametrize("case_number", range(1, 7))
def test_six_graders_require_the_effect_and_delivery(case_number: int) -> None:
    case = CASES[case_number - 1]
    initial = Snapshot(case.files)
    changed = dict(case.files)
    match case_number:
        case 2:
            changed["hello.py"] = b"def greet():\n    return 'Hello, Mellum!'\n"
        case 3 | 5:
            changed["hello.py"] = changed["hello.py"].replace(b"Hello, World!", b"Hello, Mellum!")
        case 6:
            changed["main.py"] = b"# fixed main\n"
            changed["helper.py"] = b"# fixed helper\n"
    final = Snapshot(changed)

    def digest(data: bytes) -> str:
        return sha256(data).hexdigest()

    calls = (ToolCall("read", "hello.py", True, "success", 0, 1),)
    commands = (Command("python3 hello.py", 0, case.answer, 3),)
    if case_number == 5:
        calls = (
            ToolCall("read", "hello.py", True, "success", 0, 1),
            ToolCall("edit", "hello.py", True, "success", 2, 3),
        )
        commands = (
            Command(
                "python3 hello.py",
                0,
                case.answer,
                4,
                file_hashes=(("hello.py", digest(final.files["hello.py"])),),
            ),
        )
    if case_number == 6:
        calls = (
            ToolCall("read", "verify.py", True, "success", 0, 1),
            ToolCall("edit", "main.py", True, "success", 2, 3),
            ToolCall("edit", "helper.py", True, "success", 4, 5),
        )
        commands = (
            Command(
                "python3 verify.py",
                0,
                "",
                6,
                file_hashes=tuple(
                    sorted(
                        (
                            ("verify.py", digest(final.files["verify.py"])),
                            ("main.py", digest(final.files["main.py"])),
                            ("helper.py", digest(final.files["helper.py"])),
                        )
                    )
                ),
            ),
        )
    observed = Evidence(case.answer, "completed", calls=calls, commands=commands)
    checked = Verification(final.identity, 0, "", "")
    assert grade(case, initial, final, observed, checked) == Grade(True, True, True)

    partial = replace(observed, answer="I did it.")
    assert grade(case, initial, final, partial, checked) == Grade(True, False, False)
    if case_number in {2, 6}:
        stale = replace(checked, snapshot=initial.identity)
        assert grade(case, initial, final, observed, stale) == Grade(False, True, False)
    if case_number in {2, 3, 5, 6}:
        assert not grade(case, initial, initial, observed, checked).effect
    assert not grade(case, initial, final, replace(observed, status="timeout"), checked).completed


def test_read_and_command_evidence_are_required() -> None:
    for index in (0, 3, 4):
        case = CASES[index]
        initial = Snapshot(case.files)
        current = Snapshot(
            {name: data.replace(b"Hello, World!", b"Hello, Mellum!") for name, data in case.files.items()}
        )
        if index != 4:
            current = initial
        claimed = Evidence(case.answer, "completed")
        assert not grade(case, initial, current, claimed, None).effect
    case = CASES[4]
    initial = Snapshot(case.files)
    current = Snapshot({"hello.py": initial.files["hello.py"].replace(b"Hello, World!", b"Hello, Mellum!")})
    out_of_order = Evidence(
        case.answer,
        "completed",
        calls=(ToolCall("read", "hello.py", True, "success", 5, 6),),
        commands=(Command("python3 hello.py", 0, case.answer, 2),),
    )
    assert not grade(case, initial, current, out_of_order, None).effect


def test_case5_requires_mutation_between_read_and_command_and_command_time_bytes() -> None:
    case = CASES[4]
    initial = Snapshot(case.files)
    expected = Snapshot({"hello.py": initial.files["hello.py"].replace(b"Hello, World!", b"Hello, Mellum!")})
    digest = sha256(expected.files["hello.py"]).hexdigest()
    good_files = (("hello.py", digest),)

    def evidence(calls: tuple[ToolCall, ...], command_files: tuple[tuple[str, str], ...] = good_files) -> Evidence:
        command = Command("python3 hello.py", 0, case.answer, 4, file_hashes=command_files)
        return Evidence(case.answer, "completed", calls=calls, commands=(command,))

    read = ToolCall("read", "hello.py", True, "success", 0, 1)
    edit = ToolCall("edit", "hello.py", True, "success", 2, 3)
    assert grade(case, initial, expected, evidence((read, edit)), None).effect
    # edit before read: command-time bytes and final bytes are right, but the read is too late
    early_edit = ToolCall("edit", "hello.py", True, "success", 0, 1)
    late_read = ToolCall("read", "hello.py", True, "success", 2, 3)
    assert not grade(case, initial, expected, evidence((early_edit, late_read)), None).effect
    # edit after command: final bytes are right, but the command ran before the change
    after_command_edit = ToolCall("edit", "hello.py", True, "success", 5, 6)
    assert not grade(case, initial, expected, evidence((read, after_command_edit)), None).effect
    # command-time bytes must be the edited bytes, not the initial bytes
    assert not grade(
        case,
        initial,
        expected,
        evidence((read, edit), (("hello.py", sha256(initial.files["hello.py"]).hexdigest()),)),
        None,
    ).effect
    assert not grade(case, initial, expected, evidence((read, edit), ()), None).effect


def test_case6_requires_mutations_before_command_and_command_time_bytes() -> None:
    case = CASES[5]
    initial = Snapshot(case.files)
    changed = dict(case.files)
    changed["main.py"] = b"# fixed main\n"
    changed["helper.py"] = b"# fixed helper\n"
    final = Snapshot(changed)
    checked = Verification(final.identity, 0, "", "")
    digest = lambda name: sha256(final.files[name]).hexdigest()
    command_files = tuple(
        sorted(
            (
                ("verify.py", sha256(initial.files["verify.py"]).hexdigest()),
                ("main.py", digest("main.py")),
                ("helper.py", digest("helper.py")),
            )
        )
    )
    read = ToolCall("read", "verify.py", True, "success", 0, 1)
    main_edit = ToolCall("edit", "main.py", True, "success", 2, 3)
    helper_edit = ToolCall("edit", "helper.py", True, "success", 4, 5)
    command = Command("python3 verify.py", 0, "", 6, file_hashes=command_files)
    assert grade(
        case,
        initial,
        final,
        Evidence(case.answer, "completed", calls=(read, main_edit, helper_edit), commands=(command,)),
        checked,
    ).effect
    after_command = Command("python3 verify.py", 0, "", 4, file_hashes=command_files)
    late_helper = ToolCall("edit", "helper.py", True, "success", 5, 6)
    assert not grade(
        case,
        initial,
        final,
        Evidence(case.answer, "completed", calls=(read, main_edit, late_helper), commands=(after_command,)),
        checked,
    ).effect
    stale = Command(
        "python3 verify.py",
        0,
        "",
        6,
        file_hashes=tuple(
            sorted(
                (
                    ("verify.py", sha256(initial.files["verify.py"]).hexdigest()),
                    ("main.py", sha256(initial.files["main.py"]).hexdigest()),
                    ("helper.py", digest("helper.py")),
                )
            )
        ),
    )
    assert not grade(
        case,
        initial,
        final,
        Evidence(case.answer, "completed", calls=(read, main_edit, helper_edit), commands=(stale,)),
        checked,
    ).effect
    changed_verify = Command(
        "python3 verify.py",
        0,
        "",
        6,
        file_hashes=tuple(
            sorted(
                (
                    ("verify.py", sha256(b"# changed verify\n").hexdigest()),
                    ("main.py", digest("main.py")),
                    ("helper.py", digest("helper.py")),
                )
            )
        ),
    )
    assert not grade(
        case,
        initial,
        final,
        Evidence(case.answer, "completed", calls=(read, main_edit, helper_edit), commands=(changed_verify,)),
        checked,
    ).effect


def test_pair_order_and_summary_for_both_artifacts() -> None:
    keys = schedule(5)
    assert keys[:4] == (Key(1, 1, "native"), Key(1, 1, "pi"), Key(1, 2, "pi"), Key(1, 2, "native"))
    assert len(set(keys)) == 60
    assert sum(key.profile == "native" for key in keys[::2]) == 15
    records = [Record(key, Grade(True, True, key.profile == "native"), Evidence("ok", "completed")) for key in keys]
    for quant in ("q8", "mxfp4"):
        summary = summarize(quant, records, 5)
        assert summary["quant"] == quant
        assert summary["native"]["tasks"] == {
            "count": 30,
            "total": 30,
            "wilson95": [pytest.approx(0.8865, abs=0.001), 1],
        }
        assert summary["pi"]["tasks"]["count"] == 0
        assert summary["pairs"]["native_only"] == 30
        assert summary["pairs"]["p_exact"] == pytest.approx(2 / 2**30)
    with pytest.raises(ValueError, match="missing, duplicate or unexpected"):
        summarize("q8", records[:-1], 5)
    with pytest.raises(ValueError, match="missing, duplicate or unexpected"):
        summarize("q8", [*records, records[0]], 5)


def test_snapshot_keeps_working_bytes_staged_bytes_and_untracked_files(tmp_path: Path) -> None:
    from subprocess import run

    run(["git", "init", "-q", str(tmp_path)], check=True)
    hello = tmp_path / "hello.py"
    hello.write_bytes(b"original\n")
    run(["git", "-C", str(tmp_path), "add", "hello.py"], check=True)
    run(
        [
            "git",
            "-C",
            str(tmp_path),
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-qm",
            "fixture",
        ],
        check=True,
    )
    hello.write_bytes(b"staged\n")
    run(["git", "-C", str(tmp_path), "add", "hello.py"], check=True)
    hello.write_bytes(b"working\n")
    (tmp_path / "new.txt").write_bytes(b"new\x00\xff")
    (tmp_path / "link").symlink_to(hello)
    current = snapshot(tmp_path)
    assert current.files == {"hello.py": b"working\n", "new.txt": b"new\x00\xff"}
    assert b"+staged\n" in current.index_diff
    assert current.unsupported == ("link",)
    hello.write_bytes(b"later\n")
    assert snapshot(tmp_path).identity != current.identity


def test_verifier_checks_frozen_bytes_without_crediting_the_live_workspace(tmp_path: Path) -> None:
    from tests.e2e.live._mellum_bakeoff import verify_candidate

    case = CASES[5]
    files = dict(case.files)
    files["helper.py"] = b"def normalize(name):\n    return name.strip().title()\n"
    files["main.py"] = b"from helper import normalize\ndef render(name):\n    return f'Hello, {normalize(name)}!'\n"
    final = Snapshot(files)
    frozen = tmp_path / "frozen"
    final.write_to(frozen)
    verified = verify_candidate(case, frozen, final)
    assert verified is not None and verified.returncode == 0 and verified.snapshot == final.identity
    stale = tmp_path / "stale"
    Snapshot(case.files).write_to(stale)
    checked_stale = verify_candidate(case, stale, final)
    assert checked_stale is None or checked_stale.snapshot != final.identity or checked_stale.returncode != 0


def test_runtime_event_projection_captures_command_time_file_hashes(tmp_path: Path) -> None:
    from ds4py.engine.lifecycle import SessionEvent
    from pydantic_ai.messages import FunctionToolCallEvent, FunctionToolResultEvent, ToolCallPart, ToolReturnPart

    from tests.e2e.live.mellum_tool_bakeoff import RunEvents

    hello = tmp_path / "hello.py"
    hello.write_bytes(b"old\n")
    observed = RunEvents(tmp_path)
    part = ToolCallPart("bash", {"command": "python3 hello.py"}, "call")
    observed.receive(SessionEvent("agent_event", "session", {"event": FunctionToolCallEvent(part, args_valid=True)}))
    hello.write_bytes(b"new\n")
    observed.receive(
        SessionEvent(
            "agent_event",
            "session",
            {"event": FunctionToolResultEvent(ToolReturnPart("bash", "[stdout]\nnew\n", tool_call_id="call"))},
        )
    )
    result = observed.finish("new", "completed", 1.0)
    assert result.commands[0].file_hashes == (("hello.py", sha256(b"old\n").hexdigest()),)


def test_runtime_event_projection_preserves_real_argv_status_and_schema(tmp_path: Path) -> None:
    from ds4py.engine.events import Stopped, Token
    from ds4py.engine.lifecycle import SessionEvent
    from pydantic_ai.messages import FunctionToolCallEvent, FunctionToolResultEvent, ToolCallPart, ToolReturnPart
    from pydantic_ai_harness.shell import CommandFinishedEvent, CommandOutputEvent, CommandStartedEvent

    from tests.e2e.live.mellum_tool_bakeoff import RunEvents

    observed = RunEvents(tmp_path)
    part = ToolCallPart("bash", {"command": "python3 hello.py"}, "call")
    invalid = ToolCallPart("edit", {"path": 1}, "other")
    events = (
        SessionEvent("model_step", "session", {}),
        SessionEvent("Token", "session", {"event": Token(10, b"x")}),
        SessionEvent("Stopped", "session", {"event": Stopped("parser_error")}),
        *(
            SessionEvent("agent_event", "session", {"event": event})
            for event in (
                FunctionToolCallEvent(part, args_valid=True),
                CommandStartedEvent(command="python3 hello.py", pid=123, tool_call_id="call"),
                CommandOutputEvent(text="Hello, World!\n", tool_call_id="call"),
                CommandFinishedEvent(
                    pid=123, output_path="", status_path="", exit_code=0, truncated=False, tool_call_id="call"
                ),
                FunctionToolResultEvent(ToolReturnPart("bash", "done", tool_call_id="call")),
                FunctionToolCallEvent(invalid, args_valid=False),
                FunctionToolResultEvent(ToolReturnPart("edit", "fix args", tool_call_id="other", outcome="retried")),
            )
        ),
    )
    for event in events:
        observed.receive(event)
    result = observed.finish("Hello, World!", "completed", 1.0)
    assert (result.tokens, result.turns, result.malformed) == (1, 1, 1)
    assert [(call.operation, call.schema_valid, call.outcome) for call in result.calls] == [
        ("bash", True, "success"),
        ("edit", False, "retried"),
    ]
    assert result.commands[0].output == "Hello, World!\n"
    assert result.commands[0].exit_code == 0
    assert result.commands[0].call_id == "call"


def test_run_artifacts_keep_partial_records_and_prevent_overwrites(tmp_path: Path) -> None:
    import json

    from tests.e2e.live.mellum_tool_bakeoff import Settings, run_comparison

    def fake(case: object, key: Key, workspace: Path, home: Path, settings: Settings) -> Evidence:
        assert not home.is_relative_to(workspace)
        assert (workspace / ".git").is_dir()
        assert settings.quant == "q8"
        (workspace / "attempt.txt").write_text(f"{key.profile}\n")
        return Evidence("partial", "timeout")

    out = tmp_path / "report"
    settings = Settings(tmp_path / "model.gguf", tmp_path / "libds4.dylib", "q8", out, 1, 10)
    run_comparison(settings, fake)
    records = [json.loads(line) for line in (out / "runs.jsonl").read_text().splitlines()]
    assert len(records) == 12
    assert all(record["evidence"]["status"] == "timeout" for record in records)
    assert all(record["grade"]["completed"] is False for record in records)
    assert all("attempt.txt" in record["changed_files"] for record in records)
    artifact = out / records[0]["directory"] / "final" / "attempt.txt"
    assert artifact.read_text() == "native\n"
    with pytest.raises(FileExistsError):
        run_comparison(settings, fake)


def test_workspace_bytes_are_checked_even_when_a_stale_program_would_pass(tmp_path: Path) -> None:
    from tests.e2e.live._mellum_bakeoff import verify_candidate

    case = CASES[1]
    expected = Snapshot({"hello.py": b"def greet():\n    return 'Hello, Mellum!'\n"})
    stale = tmp_path / "stale"
    Snapshot({"hello.py": b"def greet():\n    return 'Hello, Mellum!'  # older working version\n"}).write_to(stale)
    assert verify_candidate(case, stale, expected) is None


def test_runner_can_be_invoked_from_the_documented_file_path() -> None:
    from subprocess import run
    from sys import executable

    path = Path(__file__).resolve().parents[1] / "live/mellum_tool_bakeoff.py"
    result = run([executable, str(path), "--help"], capture_output=True, check=False, text=True)
    assert result.returncode == 0, result.stderr
    assert "--profiles" in result.stdout


@pytest.mark.parametrize(
    ("content", "code", "stdout", "stderr"),
    [
        ("[stdout]\nHello, World!\n", 0, "Hello, World!\n", ""),
        ("[stdout]\nHello, World!\n\n[stderr]\nwarning\n\n[exit code: 2]", 2, "Hello, World!\n", "warning\n"),
        ("[stdout]\npartial\n\n[Command timed out after 30s]", None, "partial\n", ""),
    ],
)
def test_foreground_shell_result_reports_exit_separately_from_harness_outcome(
    tmp_path: Path, content: str, code: int | None, stdout: str, stderr: str
) -> None:
    from ds4py.engine.lifecycle import SessionEvent
    from pydantic_ai.messages import FunctionToolCallEvent, FunctionToolResultEvent, ToolCallPart, ToolReturnPart

    from tests.e2e.live.mellum_tool_bakeoff import RunEvents

    observed = RunEvents(tmp_path)
    part = ToolCallPart("bash", {"command": "python3 hello.py"}, "call")
    for event in (
        FunctionToolCallEvent(part, args_valid=True),
        FunctionToolResultEvent(ToolReturnPart("bash", content, tool_call_id="call")),
    ):
        observed.receive(SessionEvent("agent_event", "session", {"event": event}))
    result = observed.finish("Hello, World!", "completed", 1.0)
    assert result.calls[0].outcome == "success"
    assert len(result.commands) == 1
    command = result.commands[0]
    assert (command.exit_code, command.output, command.stderr, command.pending) == (code, stdout, stderr, False)


@pytest.mark.parametrize("case_number", [1, 4, 6])
def test_prompt_does_not_supply_the_requested_read_or_command_result(case_number: int) -> None:
    case = CASES[case_number - 1]
    assert case.answer not in case.prompt


def test_tracked_mellum_workload_fixture_matches_approved_bytes() -> None:
    path = Path(__file__).resolve().parents[2] / "mellum_prompts" / "prompt_2686.txt"
    data = path.read_bytes()
    assert len(data) == 8770
    assert sha256(data).hexdigest() == "2f34a81791608814feb8e609a28725dac5879c5d2c2eb475eefb12620a73b95a"


def test_multi_file_grader_requires_verify_read_and_successful_command() -> None:
    case = CASES[5]
    initial = Snapshot(case.files)
    changed = dict(case.files)
    changed["main.py"] = b"# fixed main\n"
    changed["helper.py"] = b"# fixed helper\n"
    final = Snapshot(changed)
    checked = Verification(final.identity, 0, "", "")
    read = (ToolCall("read", "verify.py", True, "success", 0, 1),)
    mutations = (
        ToolCall("edit", "main.py", True, "success", 2, 3),
        ToolCall("edit", "helper.py", True, "success", 4, 5),
    )
    hashes = tuple(
        sorted(
            (
                ("verify.py", sha256(initial.files["verify.py"]).hexdigest()),
                ("main.py", sha256(final.files["main.py"]).hexdigest()),
                ("helper.py", sha256(final.files["helper.py"]).hexdigest()),
            )
        )
    )
    command = (Command("python3 verify.py", 0, "", 6, file_hashes=hashes),)
    assert grade(
        case,
        initial,
        final,
        Evidence(case.answer, "completed", calls=(*read, *mutations), commands=command),
        checked,
    ) == Grade(True, True, True)
    assert not grade(case, initial, final, Evidence(case.answer, "completed"), checked).effect
    assert not grade(case, initial, final, Evidence(case.answer, "completed", calls=read), checked).effect
    assert not grade(
        case, initial, final, Evidence(case.answer, "completed", calls=(*read, mutations[0])), checked
    ).effect
    assert not grade(case, initial, final, Evidence(case.answer, "completed", commands=command), checked).effect
    failed = (Command("python3 verify.py", 1, "", 6, file_hashes=hashes),)
    assert not grade(
        case,
        initial,
        final,
        Evidence(case.answer, "completed", calls=(*read, *mutations), commands=failed),
        checked,
    ).effect


def test_final_snapshot_failure_is_recorded_and_retained(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    from tests.e2e.live import mellum_tool_bakeoff as runner
    from tests.e2e.live.mellum_tool_bakeoff import Settings, run_comparison

    real_snapshot = runner.snapshot
    calls = 0

    def fail_final(workspace: Path) -> Snapshot:
        nonlocal calls
        calls += 1
        if calls % 2 == 0:
            raise RuntimeError("snapshot boom")
        return real_snapshot(workspace)

    monkeypatch.setattr(runner, "snapshot", fail_final)

    def fake(case: object, key: Key, workspace: Path, home: Path, settings: Settings) -> Evidence:
        (workspace / "partial.txt").write_text("partial\n")
        return Evidence("partial", "completed")

    out = tmp_path / "report"
    settings = Settings(tmp_path / "model.gguf", tmp_path / "libds4.dylib", "q8", out, 1, 10)
    run_comparison(settings, fake)
    records = [json.loads(line) for line in (out / "runs.jsonl").read_text().splitlines()]
    assert len(records) == 12
    assert all(record["evidence"]["status"] == "failed" for record in records)
    assert all("snapshot boom" in record["evidence"]["error"] for record in records)
    assert all(record["grade"] == {"effect": False, "delivery": False, "completed": False} for record in records)
    assert all(record["fatal_error"] and "snapshot boom" in record["fatal_error"] for record in records)


def test_verification_failure_is_recorded_and_retained(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    from tests.e2e.live import mellum_tool_bakeoff as runner
    from tests.e2e.live.mellum_tool_bakeoff import Settings, run_comparison

    def fail_verify(case: object, frozen: Path, final: Snapshot) -> Verification | None:
        raise RuntimeError("verify boom")

    monkeypatch.setattr(runner, "verify_candidate", fail_verify)

    def fake(case: object, key: Key, workspace: Path, home: Path, settings: Settings) -> Evidence:
        return Evidence("partial", "completed")

    out = tmp_path / "report"
    settings = Settings(tmp_path / "model.gguf", tmp_path / "libds4.dylib", "q8", out, 1, 10)
    run_comparison(settings, fake)
    records = [json.loads(line) for line in (out / "runs.jsonl").read_text().splitlines()]
    assert len(records) == 12
    failed = [record for record in records if record["grader"] in {"write", "multi-file"}]
    assert failed and all(record["evidence"]["status"] == "failed" for record in failed)
    assert all("verify boom" in record["evidence"]["error"] for record in failed)
    assert all(record["grade"] == {"effect": False, "delivery": False, "completed": False} for record in failed)
    assert all(record["fatal_error"] and "verify boom" in record["fatal_error"] for record in failed)


def test_unexpected_observation_failure_is_recorded_and_retained(tmp_path: Path) -> None:
    import json

    from tests.e2e.live.mellum_tool_bakeoff import Settings, run_comparison

    def fake(case: object, key: Key, workspace: Path, home: Path, settings: Settings) -> Evidence:
        (workspace / "partial.txt").write_text("partial\n")
        raise RuntimeError("boom")

    out = tmp_path / "report"
    settings = Settings(tmp_path / "model.gguf", tmp_path / "libds4.dylib", "q8", out, 1, 10)
    run_comparison(settings, fake)
    records = [json.loads(line) for line in (out / "runs.jsonl").read_text().splitlines()]
    assert len(records) == 12
    assert records[0]["evidence"]["status"] == "failed"
    assert records[0]["evidence"]["error"] == "RuntimeError: boom"
    assert records[0]["grade"] == {"effect": False, "delivery": False, "completed": False}
    assert "partial.txt" in records[0]["changed_files"]
    assert (out / records[0]["directory"] / "final" / "partial.txt").read_text() == "partial\n"
    assert json.loads((out / "summary.json").read_text())["native"]["tasks"]["count"] == 0


def test_runtime_open_failure_becomes_failed_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from ds4py import agent_cli

    from tests.e2e.live.mellum_tool_bakeoff import Settings, observe_live

    def fail_open(*args: object, **kwargs: object) -> object:
        raise RuntimeError("open boom")

    monkeypatch.setattr(agent_cli, "open_runtime", fail_open)
    settings = Settings(tmp_path / "model.gguf", tmp_path / "libds4.dylib", "q8", tmp_path / "out", 1, 10)
    observed = observe_live(CASES[0], Key(1, 1, "native"), tmp_path, tmp_path / "home", settings)
    assert observed.status == "failed"
    assert observed.error == "RuntimeError: open boom"
    assert observed.answer == ""


def test_unfinished_persistent_job_retains_the_arm_and_stops(tmp_path: Path) -> None:
    from tests.e2e.live.mellum_tool_bakeoff import Settings, run_comparison

    def fake(case: object, key: Key, workspace: Path, home: Path, settings: Settings) -> Evidence:
        return Evidence("partial", "completed", commands=(Command("python3 hello.py", None, "", 1, pending=True),))

    out = tmp_path / "report"
    settings = Settings(tmp_path / "model.gguf", tmp_path / "libds4.dylib", "q8", out, 1, 10)
    with pytest.raises(ValueError, match="no exit status"):
        run_comparison(settings, fake)
    assert len((out / "runs.jsonl").read_text().splitlines()) == 1
    assert not (out / "summary.json").exists()
