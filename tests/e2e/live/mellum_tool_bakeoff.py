"""Run the paired Mellum profile comparison with the pinned Satyrn runtime."""

import argparse
import asyncio
import os
import re
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from hashlib import file_digest, sha256
from json import JSONDecodeError, dumps, loads
from pathlib import Path
from platform import platform
from subprocess import check_output, run
from tempfile import TemporaryDirectory
from time import monotonic

from ds4py import EngineError, agent_cli
from ds4py.engine.events import Stopped, TextDelta, Token
from ds4py.engine.lifecycle import SessionEvent
from pydantic_ai.messages import FunctionToolCallEvent, FunctionToolResultEvent, PartEndEvent, ToolCallPart
from pydantic_ai_harness.shell import CommandFinishedEvent, CommandOutputEvent, CommandStartedEvent

from satyrn_agent.cli import SatyrnAgentExtension

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tests.e2e.live._mellum_bakeoff import (
    CASES,
    Case,
    Command,
    Evidence,
    Key,
    Record,
    Snapshot,
    Status,
    ToolCall,
    grade,
    schedule,
    snapshot,
    summarize,
    verify_candidate,
)

MODELS = {
    "69e0ac02a16586c2c9e991f1e3b8a1eb403882e7ab9e69ea01eb23dbbbc6841f": "q8",
    "cf09584a30423f6f80b0c9fe2f42e152520dabf08fecd1cad641ce21a7588166": "mxfp4",
}
OPERATIONS = {
    "read_file": "read",
    "write_file": "write",
    "edit_file": "edit",
    "run_command": "bash",
    "read": "read",
    "write": "write",
    "edit": "edit",
    "bash": "bash",
    "shell": "bash",
}
CONTEXT = 32768
TOKEN_LIMIT = 2048
REQUEST_LIMIT = 12


@dataclass(frozen=True)
class Settings:
    model: Path
    library: Path
    quant: str
    output: Path
    repetitions: int
    timeout: float
    model_sha256: str = ""
    library_sha256: str = ""


def _string_argument(args: str, field: str) -> str | None:
    try:
        decoded: object = loads(args)
    except JSONDecodeError:
        return None
    value = decoded.get(field) if isinstance(decoded, dict) else None
    return value if isinstance(value, str) else None


def _foreground_command(call: ToolCall, content: str) -> Command | None:
    """Decode the pinned shell tool's labeled result. Foreground runs emit no job events."""
    command = _string_argument(call.args, "command")
    if command is None:
        return None
    status = re.search(r"(?m)^\[(?:exit code: (?P<code>-?\d+)|Command timed out after [^\n]+)\].*$", content)
    data = content if status is None else content[: status.start()].removesuffix("\n")
    code = 0 if status is None else (int(raw) if (raw := status.group("code")) is not None else None)
    stdout, stderr = "", ""
    if data.startswith("[stdout]\n"):
        stdout, _, stderr = data.removeprefix("[stdout]\n").partition("\n[stderr]\n")
    elif data.startswith("[stderr]\n"):
        stderr = data.removeprefix("[stderr]\n")
    elif data != "(no output)" and (data or status is None):
        return None
    return Command(command, code, stdout, call.started, call.call_id, stderr=stderr)


def _workspace_file_hashes(workspace: Path) -> tuple[tuple[str, str], ...]:
    hashes = []
    for path in sorted(workspace.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        relative = path.relative_to(workspace)
        if ".git" in relative.parts:
            continue
        hashes.append((relative.as_posix(), sha256(path.read_bytes()).hexdigest()))
    return tuple(hashes)


class RunEvents:
    """Retain tool attempts and observed shell effects without reading tool-supplied paths."""

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace.resolve()
        self.calls: dict[str, ToolCall] = {}
        self.commands: list[Command] = []
        self.active: dict[int, Command] = {}
        self.command_files: dict[str, tuple[tuple[str, str], ...]] = {}
        self.text: list[str] = []
        self.sequence = 0
        self.tokens = 0
        self.turns = 0
        self.malformed = 0

    def _relative_path(self, args: str) -> str | None:
        value = _string_argument(args, "path")
        if value is None or "\0" in value:
            return None
        candidate = (self.workspace / value).resolve()
        return str(candidate.relative_to(self.workspace)) if candidate.is_relative_to(self.workspace) else None

    def _call(self, part: ToolCallPart, valid: bool | None) -> None:
        call_id = part.tool_call_id
        previous = self.calls.get(call_id)
        if previous is not None:
            if valid is not None:
                self.calls[call_id] = replace(previous, schema_valid=valid)
            return
        args = part.args if isinstance(part.args, str) else dumps(part.args, ensure_ascii=True)
        if part.tool_name in {"bash", "run_command"}:
            self.command_files[call_id] = _workspace_file_hashes(self.workspace)
        self.calls[call_id] = ToolCall(
            OPERATIONS.get(part.tool_name, part.tool_name),
            self._relative_path(args),
            valid,
            None,
            self.sequence,
            None,
            part.tool_name,
            call_id,
            args,
        )

    def _result(self, event: FunctionToolResultEvent) -> None:
        part = event.part
        if part.tool_call_id not in self.calls:
            self._call(ToolCallPart(part.tool_name, {}, part.tool_call_id), None)
        prior = self.calls[part.tool_call_id]
        self.calls[part.tool_call_id] = replace(
            prior,
            outcome=part.outcome,
            finished=self.sequence,
            result=dumps(part.content, default=str, ensure_ascii=True),
            retry_cause=part.retry.cause if part.retry is not None else None,
        )
        if (
            prior.name in {"bash", "run_command"}
            and prior.schema_valid is True
            and part.outcome == "success"
            and isinstance(part.content, str)
            and not any(command.call_id == prior.call_id for command in (*self.commands, *self.active.values()))
            and (command := _foreground_command(prior, part.content)) is not None
        ):
            self.commands.append(replace(command, file_hashes=self.command_files.pop(prior.call_id, ())))

    def _shell(self, event: CommandStartedEvent | CommandOutputEvent | CommandFinishedEvent) -> None:
        if isinstance(event, CommandStartedEvent):
            self.active[event.pid] = Command(
                event.command,
                None,
                "",
                self.sequence,
                event.tool_call_id or "",
                pending=True,
                file_hashes=_workspace_file_hashes(self.workspace),
            )
        elif isinstance(event, CommandOutputEvent):
            matches = [
                pid
                for pid, command in self.active.items()
                if event.tool_call_id is None or command.call_id == event.tool_call_id
            ]
            if len(matches) == 1:
                pid = matches[0]
                command = self.active[pid]
                self.active[pid] = replace(command, output=command.output + event.text)
        elif (command := self.active.pop(event.pid, None)) is not None:
            self.commands.append(
                replace(
                    command, exit_code=event.exit_code, complete=not event.truncated, pending=event.exit_code is None
                )
            )

    def receive(self, event: SessionEvent) -> None:
        self.sequence += 1
        part = event.payload.get("event")
        if event.kind == "model_step":
            self.turns += 1
            self.text.clear()
        elif isinstance(part, Token):
            self.tokens += 1
        elif isinstance(part, TextDelta) and not part.thinking:
            self.text.append(part.text)
        elif isinstance(part, Stopped) and part.reason == "parser_error":
            self.malformed += 1
        elif event.kind == "agent_event":
            self._agent_event(part)

    def _agent_event(self, part: object) -> None:
        if isinstance(part, FunctionToolCallEvent):
            self._call(part.part, part.args_valid)
        elif isinstance(part, PartEndEvent) and isinstance(part.part, ToolCallPart):
            self._call(part.part, None)
        elif isinstance(part, FunctionToolResultEvent):
            self._result(part)
        elif isinstance(part, (CommandStartedEvent, CommandOutputEvent, CommandFinishedEvent)):
            self._shell(part)

    def finish(self, answer: str, status: Status, seconds: float, error: str | None = None) -> Evidence:
        return Evidence(
            answer,
            status,
            tuple(self.calls.values()),
            (*self.commands, *self.active.values()),
            self.malformed,
            self.turns,
            self.tokens,
            seconds,
            error,
            "".join(self.text),
        )


def _runtime_args(settings: Settings, key: Key) -> list[str]:
    return [
        "--model",
        str(settings.model),
        "--lib",
        str(settings.library),
        "--metal",
        "--non-interactive",
        "--ctx",
        str(CONTEXT),
        "--seed",
        str(key.seed),
        "--temp",
        "0.6",
        "--top-p",
        "0.95",
        "--top-k",
        "20",
        "--min-p",
        "0",
        "--tokens",
        str(TOKEN_LIMIT),
        "--request-limit",
        str(REQUEST_LIMIT),
        "--tool-profile",
        key.profile,
    ]


def observe_live(case: Case, key: Key, workspace: Path, home: Path, settings: Settings) -> Evidence:
    extension = SatyrnAgentExtension()
    args = agent_cli.parser(extension).parse_args(_runtime_args(settings, key))
    config = extension.resolve_extension_config(args, workspace)
    events = RunEvents(workspace)
    previous = os.environ.get("DS4PY_HOME")
    os.environ["DS4PY_HOME"] = str(home)
    opened = monotonic()
    try:
        with agent_cli.open_runtime(args, workspace, extension=extension, extension_config=config) as runtime:
            if not runtime.model.session.engine.info.is_mellum:
                return events.finish(
                    "",
                    "failed",
                    monotonic() - opened,
                    "ValueError: The selected library did not open the model as Mellum",
                )
            runtime.on_event(events.receive)

            async def generate() -> str:
                async with asyncio.timeout(settings.timeout):
                    result = await runtime.run(case.prompt)
                    return result.output if isinstance(result.output, str) else ""

            started = monotonic()
            try:
                answer = asyncio.run(generate())
            except TimeoutError:
                return events.finish("", "timeout", monotonic() - started, "Turn deadline reached")
            except Exception as error:  # noqa: BLE001 - Retain every partial observation as evidence.
                return events.finish("", "failed", monotonic() - started, f"{type(error).__name__}: {error}")
            return events.finish(answer, "completed", monotonic() - started)
    except Exception as error:  # noqa: BLE001 - Runtime open failures must become retained evidence.
        return events.finish("", "failed", monotonic() - opened, f"{type(error).__name__}: {error}")
    finally:
        if previous is None:
            del os.environ["DS4PY_HOME"]
        else:
            os.environ["DS4PY_HOME"] = previous


type Observe = Callable[[Case, Key, Path, Path, Settings], Evidence]


def _git_fixture(workspace: Path) -> Snapshot:
    git = [
        "git",
        "-C",
        str(workspace),
        "-c",
        "core.hooksPath=/dev/null",
        "-c",
        "commit.gpgsign=false",
        "-c",
        "user.name=Mellum Fixture",
        "-c",
        "user.email=fixture@example.invalid",
    ]
    run([*git, "init", "-q"], check=True)
    (workspace / ".git/info/exclude").write_text("__pycache__/\n", encoding="utf-8")
    run([*git, "add", "-A"], check=True)
    run([*git, "commit", "--allow-empty", "-qm", "Bakeoff fixture"], check=True)
    return snapshot(workspace)


def _run_arm(settings: Settings, key: Key, observe: Observe) -> tuple[Record, dict[str, object]]:
    case = CASES[key.case - 1]
    directory = f"{case.number}-{case.name}-s{key.seed}-{key.profile}"
    run_dir = settings.output / directory
    run_dir.mkdir()
    fatal: str | None = None
    final: Snapshot
    with TemporaryDirectory(prefix="mellum-bakeoff-") as temp:
        workspace = Path(temp) / "work"
        Snapshot(case.files).write_to(workspace)
        initial = _git_fixture(workspace)
        initial.write_to(run_dir / "initial")
        try:
            observed = observe(case, key, workspace, run_dir / "home", settings)
        except Exception as error:  # noqa: BLE001 - Keep a failed arm and its partial workspace.
            observed = Evidence("", "failed", error=f"{type(error).__name__}: {error}")
        try:
            final = snapshot(workspace)
        except Exception as error:  # noqa: BLE001 - Keep the failed arm and flush it to JSONL.
            fatal = f"Final snapshot failed: {type(error).__name__}: {error}"
            observed = replace(observed, status="failed", error=fatal)
            final = Snapshot({}, unsupported=("final snapshot failed",))

    if fatal is None:
        try:
            final.write_to(run_dir / "final")
            (run_dir / "staged.patch").write_bytes(final.index_diff)
        except Exception as error:  # noqa: BLE001 - Keep the failed arm and flush it to JSONL.
            fatal = f"Final artifacts failed: {type(error).__name__}: {error}"
            observed = replace(observed, status="failed", error=fatal)
            final = Snapshot({}, unsupported=("final artifacts failed",))
    pending = any(command.pending for command in observed.commands)
    checked = None
    if pending and observed.status == "completed":
        observed = replace(observed, status="failed", error="Shell command did not report completion")
    if fatal is None and case.verify and not pending:
        try:
            final.write_to(run_dir / "tested")
            checked = verify_candidate(case, run_dir / "tested", final)
        except Exception as error:  # noqa: BLE001 - Keep the failed arm and flush it to JSONL.
            fatal = f"Verification failed: {type(error).__name__}: {error}"
            observed = replace(observed, status="failed", error=fatal)
            checked = None

    record = Record(key, grade(case, initial, final, observed, checked), observed)
    changed = sorted(
        name for name in initial.files.keys() | final.files.keys() if initial.files.get(name) != final.files.get(name)
    )
    artifacts = {
        "directory": directory,
        "grader": case.name,
        "prompt": case.prompt,
        "initial_snapshot": initial.identity,
        "final_snapshot": final.identity,
        "changed_files": changed,
        "unsupported": final.unsupported,
        "host_verification": asdict(checked) if checked else None,
        "fatal_error": fatal,
    }
    return record, artifacts


def run_comparison(settings: Settings, observe: Observe = observe_live) -> None:
    keys = schedule(settings.repetitions)
    settings.output.mkdir(parents=True)
    root = Path(__file__).resolve().parents[3]
    meta = asdict(settings) | {
        "satyrn_commit": check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip(),
        "uv_lock_sha256": _hash(root / "uv.lock"),
        "platform": platform(),
        "context": CONTEXT,
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0,
        "token_limit": TOKEN_LIMIT,
        "request_limit": REQUEST_LIMIT,
    }
    (settings.output / "inputs.json").write_text(dumps(meta, default=str, indent=2) + "\n", encoding="utf-8")
    records = []
    with (settings.output / "runs.jsonl").open("x", encoding="utf-8") as log:
        for key in keys:
            record, artifacts = _run_arm(settings, key, observe)
            log.write(dumps(asdict(record) | artifacts | {"quant": settings.quant}) + "\n")
            log.flush()
            records.append(record)
            if any(command.pending for command in record.evidence.commands):
                raise ValueError("A shell command reported no exit status. The partial comparison is retained.")
    report = summarize(settings.quant, records, settings.repetitions)
    (settings.output / "summary.json").write_text(dumps(report, indent=2) + "\n", encoding="utf-8")


def _hash(path: Path) -> str:
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--lib", type=Path, default=os.environ.get("SATYRN_TEST_LIB"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--profiles", choices=("native,pi",), default="native,pi")
    parser.add_argument("--order", choices=("alternating",), default="alternating")
    parser.add_argument("--repetitions", choices=range(1, 6), default=5, type=int)
    parser.add_argument("--timeout", default=180, type=int)
    args = parser.parse_args(argv)
    if args.lib is None or args.timeout < 1:
        parser.error("Supply --lib or SATYRN_TEST_LIB and use a positive timeout")
    skills = Path.home() / ".claude" / "skills"
    if skills.is_dir() and any(skills.iterdir()):
        parser.error("Use a clean benchmark account with no personal Claude skills")
    assert isinstance(args.out, Path)
    output = args.out.resolve()
    if output.exists():
        parser.error(f"Output already exists: {output}")
    try:
        model = args.model.expanduser().resolve(strict=True)
        library = args.lib.expanduser().resolve(strict=True)
        model_sha = _hash(model)
        quant = MODELS.get(model_sha)
        if quant is None:
            parser.error("Model SHA-256 does not match either published Mellum artifact")
        run_comparison(
            Settings(model, library, quant, output, args.repetitions, args.timeout, model_sha, _hash(library))
        )
    except (OSError, EngineError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
