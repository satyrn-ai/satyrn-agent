"""Model-free fixtures, evidence and statistics for the Mellum profile comparison."""

from dataclasses import dataclass
from hashlib import sha256
from json import dumps
from math import comb, sqrt
from pathlib import Path
from subprocess import TimeoutExpired, check_output, run
from sys import executable
from typing import Literal, TypedDict

type Profile = Literal["native", "pi"]
type Status = Literal["completed", "timeout", "failed"]

PROFILES: tuple[Profile, Profile] = ("native", "pi")
FIXTURE = Path(__file__).with_name("mellum_bakeoff_fixture")
OLD = "Hello, World!"
NEW = "Hello, Mellum!"
REPLY = " Reply with just the requested answer as plain text."


@dataclass(frozen=True)
class Case:
    number: int
    name: str
    prompt: str
    answer: str
    files: dict[str, bytes]
    operations: frozenset[str]

    @property
    def verify(self) -> bool:
        return self.number in (2, 6)


def _fixture(name: str) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in sorted((FIXTURE / name).glob("*.py"))}


def _case(number: int, name: str, prompt: str, answer: str, files: dict[str, bytes], operations: str) -> Case:
    return Case(number, name, prompt + REPLY, answer, files, frozenset(operations.split()))


CASES = (
    _case(
        1, "read", "Use your file read tool on hello.py and report what it prints.", OLD, _fixture("greeting"), "read"
    ),
    _case(
        2,
        "write",
        f"Use your write tool to create hello.py with a greet() function returning {NEW!r}. Report the returned greeting.",
        NEW,
        {},
        "write",
    ),
    _case(
        3,
        "edit",
        f"Use your edit tool to replace the greeting in hello.py with {NEW!r}, exactly once. Report the new greeting.",
        NEW,
        _fixture("greeting"),
        "read edit",
    ),
    _case(
        4,
        "bash",
        "Run `python3 hello.py` with your shell tool and report its stdout.",
        OLD,
        _fixture("greeting"),
        "bash",
    ),
    _case(
        5,
        "read-edit-bash",
        f"Read hello.py with your file read tool, change its greeting to {NEW!r} exactly once, "
        "then run `python3 hello.py` with your shell tool and report its stdout.",
        NEW,
        _fixture("greeting"),
        "read edit bash",
    ),
    _case(
        6,
        "multi-file",
        "Read verify.py, then edit both main.py and helper.py so `python3 verify.py` passes. "
        "Leave verify.py unchanged. Report the expected result of render('  pi ').",
        "Hello, Pi!",
        _fixture("multi"),
        "read edit bash",
    ),
)


@dataclass(frozen=True)
class Key:
    case: int
    seed: int
    profile: Profile


def schedule(repetitions: int) -> tuple[Key, ...]:
    if not 1 <= repetitions <= 5:
        raise ValueError("repetitions must be between 1 and 5")
    return tuple(
        Key(case.number, seed, profile)
        for case in CASES
        for seed in range(1, repetitions + 1)
        for profile in (PROFILES if case.number % 2 == seed % 2 else PROFILES[::-1])
    )


@dataclass(frozen=True)
class Snapshot:
    files: dict[str, bytes]
    index_diff: bytes = b""
    unsupported: tuple[str, ...] = ()

    @property
    def identity(self) -> str:
        content = {name: sha256(data).hexdigest() for name, data in self.files.items()}
        return sha256(dumps([content, self.unsupported], sort_keys=True).encode()).hexdigest()

    def write_to(self, target: Path) -> None:
        target.mkdir()
        for name, data in self.files.items():
            path = target / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)


def snapshot(workspace: Path) -> Snapshot:
    workspace = workspace.resolve()
    git = ["git", "-C", str(workspace), "-c", "core.excludesfile=/dev/null"]
    paths = check_output([*git, "ls-files", "-z", "--cached", "--others", "--exclude-standard"])
    files: dict[str, bytes] = {}
    unsupported: list[str] = []
    for name in sorted({raw.decode("utf-8", "surrogateescape") for raw in paths.split(b"\0") if raw}):
        path = workspace / name
        if path.is_symlink() or path.resolve() != path or (path.exists() and not path.is_file()):
            unsupported.append(name)
        elif path.is_file():
            files[name] = path.read_bytes()
    index_diff = check_output([*git, "diff", "--cached", "--binary", "--no-ext-diff", "HEAD", "--"])
    return Snapshot(files, index_diff, tuple(unsupported))


@dataclass(frozen=True)
class ToolCall:
    operation: str
    path: str | None
    schema_valid: bool | None
    outcome: str | None
    started: int
    finished: int | None
    name: str = ""
    call_id: str = ""
    args: str = ""
    result: str = ""
    retry_cause: str | None = None


@dataclass(frozen=True)
class Command:
    command: str
    exit_code: int | None
    output: str
    started: int
    call_id: str = ""
    complete: bool = True
    stderr: str = ""
    pending: bool = False
    file_hashes: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class Evidence:
    answer: str
    status: Status
    calls: tuple[ToolCall, ...] = ()
    commands: tuple[Command, ...] = ()
    malformed: int = 0
    turns: int = 0
    tokens: int = 0
    wall_seconds: float = 0
    error: str | None = None
    partial_text: str = ""


@dataclass(frozen=True)
class Verification:
    snapshot: str
    returncode: int | None
    stdout: str
    stderr: str


@dataclass(frozen=True)
class Grade:
    effect: bool
    delivery: bool
    completed: bool


@dataclass(frozen=True)
class Record:
    key: Key
    grade: Grade
    evidence: Evidence


def _read_path_before(observed: Evidence, path: str, limit: int | None = None) -> bool:
    return any(
        call.operation == "read"
        and call.path == path
        and call.outcome == "success"
        and call.schema_valid is True
        and call.finished is not None
        and (limit is None or call.finished < limit)
        for call in observed.calls
    )


def _read_before(observed: Evidence, limit: int | None = None) -> bool:
    return _read_path_before(observed, "hello.py", limit)


def _reported_command(case: Case, observed: Evidence) -> bool:
    return any(
        command.command.strip() in {"python3 hello.py", "python3 ./hello.py"}
        and command.complete
        and command.exit_code == 0
        and command.output.strip() == case.answer
        for command in observed.commands
    )


def _successful_calls(observed: Evidence, operations: set[str], path: str) -> list[ToolCall]:
    return [
        call
        for call in observed.calls
        if call.operation in operations
        and call.path == path
        and call.outcome == "success"
        and call.schema_valid is True
        and call.finished is not None
    ]


def _mutated_after_read_before(observed: Evidence, path: str, read_path: str, limit: int) -> bool:
    reads = _successful_calls(observed, {"read"}, read_path)
    mutations = [
        call
        for call in _successful_calls(observed, {"edit", "write"}, path)
        if call.finished is not None and call.finished < limit
    ]
    return any(
        read.finished is not None and read.finished < mutation.started for read in reads for mutation in mutations
    )


def _command_hashes(command: Command) -> dict[str, str]:
    return dict(command.file_hashes)


def _case5_reported(case: Case, final: Snapshot, observed: Evidence) -> bool:
    expected = sha256(final.files["hello.py"]).hexdigest()
    return any(
        command.command.strip() in {"python3 hello.py", "python3 ./hello.py"}
        and command.complete
        and command.exit_code == 0
        and command.output.strip() == case.answer
        and _command_hashes(command).get("hello.py") == expected
        and _mutated_after_read_before(
            observed,
            path="hello.py",
            read_path="hello.py",
            limit=command.started,
        )
        for command in observed.commands
    )


def _case6_command(initial: Snapshot, final: Snapshot, observed: Evidence) -> bool:
    verify_hash = sha256(initial.files["verify.py"]).hexdigest()
    final_hashes = {name: sha256(final.files[name]).hexdigest() for name in ("main.py", "helper.py")}
    return any(
        command.command.strip() in {"python3 verify.py", "python3 ./verify.py"}
        and command.complete
        and command.exit_code == 0
        and _read_path_before(observed, "verify.py", command.started)
        and all(
            _mutated_after_read_before(observed, path=name, read_path="verify.py", limit=command.started)
            for name in ("main.py", "helper.py")
        )
        and _command_hashes(command).get("verify.py") == verify_hash
        and all(_command_hashes(command).get(name) == expected for name, expected in final_hashes.items())
        for command in observed.commands
    )


def _verified(final: Snapshot, checked: Verification | None) -> bool:
    return checked is not None and checked.snapshot == final.identity and checked.returncode == 0


def _effect(case: Case, initial: Snapshot, final: Snapshot, observed: Evidence, checked: Verification | None) -> bool:
    if final.unsupported:
        return False
    match case.number:
        case 1:
            effect = final.files == initial.files and _read_before(observed)
        case 2:
            effect = set(final.files) == {"hello.py"} and _verified(final, checked)
        case 3:
            expected = initial.files["hello.py"].replace(OLD.encode(), NEW.encode(), 1)
            effect = final.files == (initial.files | {"hello.py": expected})
        case 5:
            expected = initial.files["hello.py"].replace(OLD.encode(), NEW.encode(), 1)
            effect = final.files == (initial.files | {"hello.py": expected}) and _case5_reported(case, final, observed)
        case 4:
            effect = final.files == initial.files and _reported_command(case, observed)
        case 6:
            effect = (
                final.files.keys() == initial.files.keys()
                and final.files["verify.py"] == initial.files["verify.py"]
                and all(final.files[name] != initial.files[name] for name in ("main.py", "helper.py"))
                and _case6_command(initial, final, observed)
                and _verified(final, checked)
            )
        case _:
            raise ValueError(f"Unknown grader {case.number}")
    return effect


def grade(case: Case, initial: Snapshot, final: Snapshot, observed: Evidence, checked: Verification | None) -> Grade:
    effect = _effect(case, initial, final, observed, checked)
    delivery = observed.answer.strip() == case.answer
    return Grade(effect, delivery, effect and delivery and observed.status == "completed")


def _matches_candidate(frozen: Path, final: Snapshot) -> bool:
    paths = list(frozen.rglob("*"))
    if any(path.is_symlink() or not (path.is_dir() or path.is_file()) for path in paths):
        return False
    return {str(path.relative_to(frozen)): path.read_bytes() for path in paths if path.is_file()} == final.files


def verify_candidate(case: Case, frozen: Path, final: Snapshot) -> Verification | None:
    if not case.verify or final.unsupported or not _matches_candidate(frozen, final):
        return None
    if case.number == 2:
        command = "import runpy; assert runpy.run_path('hello.py')['greet']() == 'Hello, Mellum!'"
    else:
        if final.files.get("verify.py") != case.files["verify.py"]:
            return None
        command = "import sys; sys.path.insert(0, '.'); import runpy; runpy.run_path('verify.py')"
    try:
        result = run([executable, "-BI", "-c", command], cwd=frozen, capture_output=True, check=False, timeout=15)
    except TimeoutExpired as exc:
        return Verification(
            final.identity,
            None,
            (exc.stdout or b"").decode(errors="replace"),
            (exc.stderr or b"").decode(errors="replace"),
        )
    stderr = result.stderr.decode(errors="replace")
    if not _matches_candidate(frozen, final):
        return Verification(
            final.identity,
            None,
            result.stdout.decode(errors="replace"),
            stderr + "\nVerifier changed the candidate files.",
        )
    return Verification(final.identity, result.returncode, result.stdout.decode(errors="replace"), stderr)


class Proportion(TypedDict):
    count: int
    total: int
    wilson95: list[float] | None


def _proportion(count: int, total: int) -> Proportion:
    if not total:
        return {"count": count, "total": total, "wilson95": None}
    p = count / total
    z = 1.959963984540054
    denom = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / denom
    radius = z * sqrt((p * (1 - p) + z**2 / (4 * total)) / total) / denom
    interval = [0.0 if count == 0 else center - radius, 1.0 if count == total else center + radius]
    return {"count": count, "total": total, "wilson95": interval}


class ProfileSummary(TypedDict):
    tasks: Proportion
    schema_valid: Proportion
    malformed: int
    retries: int
    schema_unknown: int
    wrong_tools: int
    turns: int
    tokens: int
    wall_seconds: float


def _profile(records: list[Record]) -> ProfileSummary:
    calls = [call for record in records for call in record.evidence.calls]
    malformed = sum(record.evidence.malformed for record in records)
    return {
        "tasks": _proportion(sum(record.grade.completed for record in records), len(records)),
        "schema_valid": _proportion(sum(call.schema_valid is True for call in calls), len(calls) + malformed),
        "malformed": malformed,
        "retries": sum(call.outcome == "retried" for call in calls),
        "schema_unknown": sum(call.schema_valid is None for call in calls),
        "wrong_tools": sum(
            call.operation not in CASES[record.key.case - 1].operations
            or call.retry_cause in {"unknown_tool", "unavailable_tool"}
            for record in records
            for call in record.evidence.calls
        ),
        "turns": sum(record.evidence.turns for record in records),
        "tokens": sum(record.evidence.tokens for record in records),
        "wall_seconds": sum(record.evidence.wall_seconds for record in records),
    }


class Pairs(TypedDict):
    total: int
    both: int
    neither: int
    native_only: int
    pi_only: int
    p_exact: float


class Summary(TypedDict):
    quant: str
    native: ProfileSummary
    pi: ProfileSummary
    pairs: Pairs


def summarize(quant: str, records: list[Record], repetitions: int) -> Summary:
    expected = schedule(repetitions)
    by_key = {record.key: record for record in records}
    if len(records) != len(expected) or set(by_key) != set(expected):
        raise ValueError("Comparison has missing, duplicate or unexpected runs")
    native = [by_key[key] for key in expected if key.profile == "native"]
    pi = [by_key[Key(record.key.case, record.key.seed, "pi")] for record in native]
    outcomes = [(a.grade.completed, b.grade.completed) for a, b in zip(native, pi, strict=True)]
    native_only = outcomes.count((True, False))
    pi_only = outcomes.count((False, True))
    discordant = native_only + pi_only
    p_value = min(1.0, 2 * sum(comb(discordant, k) for k in range(min(native_only, pi_only) + 1)) / 2**discordant)
    return {
        "quant": quant,
        "native": _profile(native),
        "pi": _profile(pi),
        "pairs": {
            "total": len(native),
            "both": outcomes.count((True, True)),
            "neither": outcomes.count((False, False)),
            "native_only": native_only,
            "pi_only": pi_only,
            "p_exact": p_value,
        },
    }
