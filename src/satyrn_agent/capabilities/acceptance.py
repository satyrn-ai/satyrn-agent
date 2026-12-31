"""Authoritative public acceptance verification and bounded completion enforcement."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import re
import signal
import sys
import tempfile
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, override

from pydantic_ai import AgentRunResult, CallToolsNode, DeferredToolRequests, PendingModelResponse
from pydantic_ai.capabilities import AbstractCapability, AgentNode, Hooks, NodeResult
from pydantic_ai.exceptions import OutputRetriesExceeded
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    ModelResponseRejectedEvent,
    RetryFeedbackPart,
    SystemPromptPart,
)
from pydantic_ai_harness import Goal, RequireVerification
from pydantic_ai_harness.require_verification import CompletionUnverifiedEvent
from pydantic_ai_harness.wrap_up_at_limits import WrapUpPart
from pydantic_graph import End

from satyrn_agent.errors import ConfigurationError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ds4py import Session
    from pydantic_ai import RunContext

ACCEPTANCE_CHECK_TIMEOUT_SECONDS = 60
"""The longest time that one acceptance command can run."""

VERIFICATION_MAX_ATTEMPTS = 2
"""The maximum number of RequireVerification redirects in one run."""

GOAL_OUTPUT_RETRIES = 2
"""The maximum number of Goal output retries in one run."""

ACCEPTANCE_OUTPUT_LIMIT = 2000
"""The maximum captured output characters read from each command stream."""

ACCEPTANCE_GAP_OUTPUT_CHARS = 600
"""The maximum output characters included in one rejection gap message."""

ACCEPTANCE_GOAL_TEXT = "Complete the task so the declared public acceptance check passes after your final code edit."

ACCEPTANCE_MANIFEST_SCHEMA_VERSION = 1
"""The schema version of the ordered acceptance manifest."""

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_PREVIOUS_RESPONSE_OFFSET = 2


@dataclass(frozen=True)
class AcceptanceStep:
    """One approved public acceptance step for one prompt index."""

    file: str
    sha256: str
    command: tuple[str, ...]


class AcceptancePolicyInputs(Protocol):
    """The acceptance policy fields of one runtime input value."""

    @property
    def require_verification(self) -> bool: ...

    @property
    def acceptance_goal(self) -> bool: ...

    @property
    def acceptance_file(self) -> str | None: ...

    @property
    def acceptance_sha256(self) -> str | None: ...

    @property
    def acceptance_command(self) -> tuple[str, ...]: ...

    @property
    def acceptance_manifest_sha256(self) -> str | None: ...

    @property
    def acceptance_steps(self) -> tuple[AcceptanceStep, ...]: ...


def acceptance_command_sha256(command: Sequence[str]) -> str:
    """Return the stable digest of the declared acceptance command."""
    return hashlib.sha256("\0".join(command).encode()).hexdigest()


def acceptance_configuration(inputs: AcceptancePolicyInputs) -> dict[str, object]:
    """Return the policy block recorded when an acceptance policy flag is on."""
    if inputs.acceptance_steps:
        if inputs.acceptance_manifest_sha256 is None:
            raise ConfigurationError("ordered acceptance policy requires a manifest digest")
        return {
            "require_verification": inputs.require_verification,
            "acceptance_goal": inputs.acceptance_goal,
            "verification_max_attempts": VERIFICATION_MAX_ATTEMPTS,
            "goal_output_retries": GOAL_OUTPUT_RETRIES,
            "acceptance_manifest_sha256": inputs.acceptance_manifest_sha256,
            "acceptance_steps": [
                {
                    "file": step.file,
                    "sha256": step.sha256,
                    "command_sha256": acceptance_command_sha256(step.command),
                }
                for step in inputs.acceptance_steps
            ],
            "acceptance_timeout_seconds": ACCEPTANCE_CHECK_TIMEOUT_SECONDS,
        }
    return {
        "require_verification": inputs.require_verification,
        "acceptance_goal": inputs.acceptance_goal,
        "verification_max_attempts": VERIFICATION_MAX_ATTEMPTS,
        "goal_output_retries": GOAL_OUTPUT_RETRIES,
        "acceptance_file": inputs.acceptance_file,
        "acceptance_sha256": inputs.acceptance_sha256,
        "acceptance_command_sha256": acceptance_command_sha256(inputs.acceptance_command),
        "acceptance_timeout_seconds": ACCEPTANCE_CHECK_TIMEOUT_SECONDS,
    }


def _validate_acceptance_file(project_dir: Path, file: str) -> Path:
    """Validate one project-relative acceptance file and require it to exist."""
    raw = Path(file)
    if raw.is_absolute():
        raise ConfigurationError(f"acceptance file path must be relative to the project: {file}")
    resolved = (project_dir / raw).resolve()
    root = project_dir.resolve()
    if not resolved.is_relative_to(root):
        raise ConfigurationError(f"acceptance file path leaves the project: {file}")
    if not resolved.is_file():
        raise ConfigurationError(f"acceptance file does not exist: {file}")
    return resolved


def validate_acceptance_declaration(
    project_dir: Path,
    *,
    file: str | None,
    sha256: str | None,
    command: Sequence[str],
) -> None:
    """Validate one complete acceptance declaration before a run starts."""
    if file is None or not file.strip():
        raise ConfigurationError("acceptance policy requires --acceptance-file or --acceptance-manifest")
    if sha256 is None or _SHA256.fullmatch(sha256) is None:
        raise ConfigurationError("--acceptance-sha256 must be 64 lowercase hex characters")
    if not command:
        raise ConfigurationError("acceptance policy requires --acceptance-command")
    if any(not token for token in command):
        raise ConfigurationError("--acceptance-command must not contain an empty token")
    if not any("{python}" in token for token in command):
        raise ConfigurationError("--acceptance-command must include {python}")
    _validate_acceptance_file(project_dir, file)


def _validate_acceptance_step_values(
    project_dir: Path,
    *,
    file: str,
    sha256: str,
    command: Sequence[str],
) -> AcceptanceStep:
    """Validate one ordered acceptance step and return its frozen value."""
    if not file.strip():
        raise ConfigurationError("acceptance manifest step file must be a non-empty string")
    raw = Path(file)
    if raw.is_absolute():
        raise ConfigurationError(f"acceptance manifest step file must be relative to the project: {file}")
    resolved = (project_dir / raw).resolve()
    root = project_dir.resolve()
    if not resolved.is_relative_to(root):
        raise ConfigurationError(f"acceptance manifest step file leaves the project: {file}")
    if not resolved.is_file():
        raise ConfigurationError(f"acceptance manifest step file does not exist: {file}")
    if _SHA256.fullmatch(sha256) is None:
        raise ConfigurationError("acceptance manifest step sha256 must be 64 lowercase hex characters")
    if not command:
        raise ConfigurationError("acceptance manifest step command must not be empty")
    if any(not token for token in command):
        raise ConfigurationError("acceptance manifest step command must not contain an empty token")
    if not any("{python}" in token for token in command):
        raise ConfigurationError("acceptance manifest step command must include {python}")
    return AcceptanceStep(file=file, sha256=sha256, command=tuple(command))


def _validate_distinct_steps(steps: Sequence[AcceptanceStep]) -> None:
    """Refuse duplicate step files or duplicate step commands."""
    files = [step.file for step in steps]
    if len(set(files)) != len(files):
        raise ConfigurationError("acceptance manifest must use distinct files")
    commands = [tuple(step.command) for step in steps]
    if len(set(commands)) != len(commands):
        raise ConfigurationError("acceptance manifest must use distinct commands")


def validate_acceptance_steps(
    project_dir: Path,
    steps: Sequence[AcceptanceStep],
    manifest_sha256: str | None,
) -> None:
    """Validate parsed ordered acceptance steps before a run starts."""
    if not steps:
        raise ConfigurationError("ordered acceptance policy requires acceptance steps")
    if manifest_sha256 is None or _SHA256.fullmatch(manifest_sha256) is None:
        raise ConfigurationError("--acceptance-manifest-sha256 must be 64 lowercase hex characters")
    for step in steps:
        _validate_acceptance_step_values(
            project_dir,
            file=step.file,
            sha256=step.sha256,
            command=step.command,
        )
    _validate_distinct_steps(steps)


def _manifest_step(project_dir: Path, raw_step: object) -> AcceptanceStep:
    """Validate one manifest step object and return its frozen step."""
    if not isinstance(raw_step, dict):
        raise ConfigurationError("acceptance manifest step must be a JSON object")
    if set(raw_step) != {"file", "sha256", "command"}:
        raise ConfigurationError("acceptance manifest step fields must be file, sha256, and command")
    file = raw_step.get("file")
    sha256 = raw_step.get("sha256")
    command = raw_step.get("command")
    if not isinstance(file, str):
        raise ConfigurationError("acceptance manifest step file must be a non-empty string")
    if not isinstance(sha256, str):
        raise ConfigurationError("acceptance manifest step sha256 must be 64 lowercase hex characters")
    if not isinstance(command, list):
        raise ConfigurationError("acceptance manifest step command must be a list of strings")
    tokens: list[str] = []
    for token in command:
        if not isinstance(token, str):
            raise ConfigurationError("acceptance manifest step command must be a list of strings")
        tokens.append(token)
    return _validate_acceptance_step_values(project_dir, file=file, sha256=sha256, command=tokens)


def _manifest_steps(project_dir: Path, raw_steps: object) -> tuple[AcceptanceStep, ...]:
    """Validate the manifest step list and return the ordered steps."""
    if not isinstance(raw_steps, list):
        raise ConfigurationError("acceptance manifest steps must be a list")
    if not raw_steps:
        raise ConfigurationError("acceptance manifest steps must not be empty")
    return tuple(_manifest_step(project_dir, raw_step) for raw_step in raw_steps)


def load_acceptance_manifest(
    manifest_path: Path,
    *,
    approved_sha256: str | None,
    project_dir: Path,
    expected_steps: int | None = None,
) -> tuple[AcceptanceStep, ...]:
    """Read and validate one approved ordered acceptance manifest."""
    if approved_sha256 is None or _SHA256.fullmatch(approved_sha256) is None:
        raise ConfigurationError("--acceptance-manifest-sha256 must be 64 lowercase hex characters")
    try:
        content = manifest_path.read_bytes()
    except OSError as error:
        raise ConfigurationError(
            f"acceptance manifest does not exist or cannot be read: {manifest_path}: {error}"
        ) from error
    if hashlib.sha256(content).hexdigest() != approved_sha256:
        raise ConfigurationError("acceptance manifest does not match the approved digest")
    try:
        document = json.loads(content.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ConfigurationError(f"acceptance manifest is not valid JSON: {error}") from error
    if not isinstance(document, dict):
        raise ConfigurationError("acceptance manifest must be a JSON object")
    if set(document) != {"schema_version", "steps"}:
        raise ConfigurationError("acceptance manifest requires schema_version and steps only")
    schema_version = document.get("schema_version")
    if isinstance(schema_version, bool) or schema_version != ACCEPTANCE_MANIFEST_SCHEMA_VERSION:
        raise ConfigurationError("acceptance manifest schema_version must be 1")
    steps = _manifest_steps(project_dir, document.get("steps"))
    if expected_steps is not None and len(steps) != expected_steps:
        raise ConfigurationError(
            f"acceptance manifest must have one step per prompt: {len(steps)} steps for {expected_steps} prompts"
        )
    _validate_distinct_steps(steps)
    return steps


def _resolve_python() -> str:
    """Prefer the seeded project interpreter, which owns the case test dependencies."""
    environment = os.environ.get("UV_PROJECT_ENVIRONMENT")
    if environment is not None and environment != "":
        candidate = Path(environment) / "bin" / "python"
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return sys.executable


def _resolve_command(command: Sequence[str]) -> tuple[str, ...]:
    return tuple(token.replace("{python}", _resolve_python()) for token in command)


def _file_digest(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _tail(path: Path, limit: int) -> str:
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            start = max(0, size - limit)
            handle.seek(start)
            data = handle.read(limit)
        return data.decode("utf-8", errors="replace").strip()
    except OSError:
        return ""


async def run_acceptance_check(
    project_dir: Path,
    *,
    acceptance_file: str,
    acceptance_sha256: str,
    acceptance_command: Sequence[str],
    timeout_seconds: float | None = None,
) -> tuple[bool, str, dict[str, object]]:
    """Run one bounded acceptance command and report pass, gap, and event data."""
    timeout = ACCEPTANCE_CHECK_TIMEOUT_SECONDS if timeout_seconds is None else timeout_seconds
    started = time.monotonic()
    check_path = project_dir / acceptance_file
    digest_before = _file_digest(check_path)
    digest_after = digest_before

    def result(
        *,
        passed: bool,
        exit_code: int | None,
        timed_out: bool,
        digest_matches: bool,
        gap: str,
    ) -> tuple[bool, str, dict[str, object]]:
        return (
            passed,
            gap,
            {
                "passed": passed,
                "exit_code": exit_code,
                "timed_out": timed_out,
                "approved_sha256": acceptance_sha256,
                "acceptance_sha256_before": digest_before,
                "acceptance_sha256_after": digest_after,
                "digest_ok": digest_matches,
                "duration_seconds": round(time.monotonic() - started, 3),
            },
        )

    if digest_before != acceptance_sha256:
        return result(
            passed=False,
            exit_code=None,
            timed_out=False,
            digest_matches=False,
            gap="The acceptance check file does not match the approved digest.",
        )

    command = _resolve_command(acceptance_command)
    with tempfile.TemporaryDirectory(prefix="satyrn-acceptance-") as temporary:
        stdout_path = Path(temporary) / "stdout"
        stderr_path = Path(temporary) / "stderr"
        try:
            with stdout_path.open("wb") as stdout_file, stderr_path.open("wb") as stderr_file:
                process = await asyncio.create_subprocess_exec(
                    *command,
                    cwd=project_dir,
                    stdout=stdout_file,
                    stderr=stderr_file,
                    start_new_session=True,
                )
                timed_out = False
                try:
                    await asyncio.wait_for(process.wait(), timeout=timeout)
                except TimeoutError:
                    timed_out = True
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                    await process.wait()
        except OSError as error:
            return result(
                passed=False,
                exit_code=None,
                timed_out=False,
                digest_matches=True,
                gap=f"The acceptance check could not start: {error}",
            )
        combined = " ".join(
            part
            for part in (_tail(stdout_path, ACCEPTANCE_OUTPUT_LIMIT), _tail(stderr_path, ACCEPTANCE_OUTPUT_LIMIT))
            if part
        ).strip()
        digest_after = _file_digest(check_path)
        digest_matches = digest_after == acceptance_sha256
        exit_code = None if timed_out else process.returncode
        passed = exit_code == 0 and digest_matches and not timed_out
        if timed_out:
            seconds = int(timeout) if timeout >= 1 else timeout
            gap = f"The acceptance check did not finish within {seconds} seconds."
        elif not digest_matches:
            gap = "The acceptance check file changed during the check and does not match the approved digest."
        elif not passed:
            summary = combined[-ACCEPTANCE_GAP_OUTPUT_CHARS:]
            gap = f"The acceptance check failed with exit code {exit_code}."
            if summary:
                gap = f"{gap} Output: {summary}"
        else:
            gap = ""
        return result(
            passed=passed,
            exit_code=exit_code,
            timed_out=timed_out,
            digest_matches=digest_matches,
            gap=gap,
        )


def _wrapped_up(messages: Sequence[ModelMessage]) -> bool:
    """Return whether the latest model response answered a wrap-up request."""
    responses = [index for index, message in enumerate(messages) if isinstance(message, ModelResponse)]
    start = responses[-_PREVIOUS_RESPONSE_OFFSET] + 1 if len(responses) >= _PREVIOUS_RESPONSE_OFFSET else 0
    end = responses[-1] if responses else 0
    return any(isinstance(part, WrapUpPart) for message in messages[start:end] for part in message.parts)


@dataclass(kw_only=True)
class _EventedRequireVerification(RequireVerification[object]):
    """Emit one session event for each verification redirect."""

    session: Session | None = field(default=None, repr=False, compare=False)

    @override
    async def after_node_run(
        self,
        ctx: RunContext[object],
        *,
        node: AgentNode[object],
        result: NodeResult[object],
    ) -> NodeResult[object]:
        """Send an unverified run back with a ds4-py-compatible instruction part."""
        if not (
            isinstance(node, CallToolsNode)
            and node.model_response.model_name is not None
            and isinstance(result, End)
            and not isinstance(getattr(result.data, "output", None), DeferredToolRequests | PendingModelResponse)
            and (self._edits or self._edited_before_resume(ctx.messages, ctx.run_id))
            and not (self._results and all(self._results.values()))
        ):
            return result
        if (
            self._attempts < self.max_attempts
            and (not self._attempts or self._calls > self._calls_at_redirect)
            and not _wrapped_up(ctx.messages)
        ):
            self._attempts += 1
            self._calls_at_redirect = self._calls
            ctx.instrumentation.record_decision(
                "verification required",
                attributes={"pydantic_ai.require_verification.attempt": self._attempts},
            )
            # The installed ds4-py pin renders InstructionPart and rejects capability parts.
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Capability 'require_verification' enqueued a bare")
                ctx.enqueue(
                    SystemPromptPart(content=self.instructions, scope="conversation"),
                    priority="when_idle",
                )
            if self.session is not None:
                self.session.emit(
                    "verification_redirect",
                    attempt=self._attempts,
                    max_attempts=self.max_attempts,
                )
        elif not self._reported:
            self._reported = True
            ctx.instrumentation.record_decision(
                "completion unverified",
                attributes={"pydantic_ai.require_verification.attempts": self._attempts},
            )
            failed = [command for command, passed in self._results.items() if not passed]
            await ctx.emit(CompletionUnverifiedEvent(attempts=self._attempts, failed_commands=failed))
        return result


@dataclass
class _GoalRunState:
    rejected_since_start: int = 0
    accepted: bool = False
    exhausted: bool = False
    retry_sources: list[str] = field(default_factory=list)
    goal_rejection_pending: bool = False

    def reset(self) -> None:
        self.rejected_since_start = 0
        self.accepted = False
        self.exhausted = False
        self.retry_sources.clear()
        self.goal_rejection_pending = False

    def record_retry(self, cause: str) -> None:
        if cause == "model_retry" and self.goal_rejection_pending:
            self.retry_sources.append("goal")
        else:
            self.retry_sources.append(cause)
        self.goal_rejection_pending = False

    def exhausted_only_by_goal(self, retries: int) -> bool:
        return (
            not self.accepted
            and len(self.retry_sources) == retries + 1
            and all(source == "goal" for source in self.retry_sources)
        )


@dataclass
class _PromptState:
    """Track the one-based prompt boundary in the single saved conversation."""

    index: int = 0

    def advance(self) -> int:
        self.index += 1
        return self.index


@dataclass
class _AcceptanceGoalVerifier:
    """Check the declared acceptance command before accepting a final answer."""

    session: Session | None
    project_dir: Path
    acceptance_file: str | None
    acceptance_sha256: str | None
    acceptance_command: Sequence[str]
    steps: tuple[AcceptanceStep, ...] | None
    prompt_state: _PromptState
    state: _GoalRunState

    def _active_declaration(self) -> tuple[str, str, Sequence[str]]:
        prompt_index = self.prompt_state.index
        if prompt_index < 1:
            raise ConfigurationError("acceptance check ran before a prompt started")
        if self.steps is not None:
            if prompt_index > len(self.steps):
                raise ConfigurationError(
                    f"acceptance manifest must have one step per prompt: prompt {prompt_index} has no step"
                )
            step = self.steps[prompt_index - 1]
            return step.file, step.sha256, step.command
        if self.acceptance_file is None or self.acceptance_sha256 is None:
            raise ConfigurationError("acceptance policy requires an acceptance declaration")
        return (
            self.acceptance_file,
            self.acceptance_sha256,
            self.acceptance_command,
        )

    async def __call__(self, ctx: RunContext[object], output: object) -> str | None:
        del ctx, output
        prompt_index = self.prompt_state.index
        acceptance_file, acceptance_sha256, acceptance_command = self._active_declaration()
        passed, gap, event = await run_acceptance_check(
            self.project_dir,
            acceptance_file=acceptance_file,
            acceptance_sha256=acceptance_sha256,
            acceptance_command=acceptance_command,
        )
        if self.session is not None:
            self.session.emit("acceptance_check", prompt_index=prompt_index, **event)
        if passed:
            self.state.accepted = True
            self.state.rejected_since_start = 0
            if self.session is not None:
                self.session.emit("goal_accepted", prompt_index=prompt_index)
            return None
        self.state.accepted = False
        self.state.rejected_since_start += 1
        self.state.goal_rejection_pending = True
        if self.session is not None:
            self.session.emit("goal_rejected", prompt_index=prompt_index, reason=gap)
        return gap


def acceptance_capabilities(
    session: Session | None,
    project_dir: Path,
    inputs: AcceptancePolicyInputs,
) -> tuple[AbstractCapability[object], ...]:
    """Return the default-off acceptance gate capabilities for one run."""
    if not inputs.require_verification and not inputs.acceptance_goal:
        return ()
    project = Path(project_dir)
    steps: tuple[AcceptanceStep, ...] | None = None
    if inputs.acceptance_steps:
        if inputs.acceptance_file is not None or inputs.acceptance_sha256 is not None or inputs.acceptance_command:
            raise ConfigurationError(
                "acceptance policy must not combine acceptance_steps with single acceptance declaration"
            )
        validate_acceptance_steps(project, inputs.acceptance_steps, inputs.acceptance_manifest_sha256)
        steps = inputs.acceptance_steps
    else:
        validate_acceptance_declaration(
            project,
            file=inputs.acceptance_file,
            sha256=inputs.acceptance_sha256,
            command=inputs.acceptance_command,
        )
    acceptance_file = inputs.acceptance_file
    acceptance_sha256 = inputs.acceptance_sha256
    state = _GoalRunState()
    prompt_state = _PromptState()

    def emit(kind: str, **payload: object) -> None:
        if session is not None:
            session.emit(kind, **payload)

    def before_run(_ctx: RunContext[object]) -> None:
        prompt_index = prompt_state.advance()
        if steps is not None and prompt_index > len(steps):
            raise ConfigurationError(
                f"acceptance manifest must have one step per prompt: prompt {prompt_index} has no step"
            )
        state.reset()

    async def run_error(_ctx: RunContext[object], *, error: BaseException) -> AgentRunResult[object]:
        if (
            inputs.acceptance_goal
            and isinstance(error, OutputRetriesExceeded)
            and error.tool_name is None
            and error.last_cause == "model_retry"
            and not state.exhausted
            and state.exhausted_only_by_goal(error.max_retries)
        ):
            state.exhausted = True
            emit(
                "goal_exhausted",
                rejections=state.rejected_since_start,
                prompt_index=prompt_state.index,
            )
        raise error

    async def on_event(ctx: RunContext[object], event: object) -> None:
        del ctx
        if isinstance(event, ModelResponseRejectedEvent) and isinstance(event.reason, RetryFeedbackPart):
            state.record_retry(event.reason.retry.cause)
        if isinstance(event, CompletionUnverifiedEvent):
            emit(
                "completion_unverified",
                attempts=event.attempts,
                failed_commands=list(event.failed_commands),
            )

    hooks: Hooks[object] = Hooks(
        id="acceptance_verification_hooks",
        before_run=before_run,
        run_error=run_error,
        event=on_event,
    )
    capabilities: list[AbstractCapability[object]] = [hooks]
    if inputs.require_verification:
        capabilities.append(
            _EventedRequireVerification(
                id="require_verification",
                max_attempts=VERIFICATION_MAX_ATTEMPTS,
                session=session,
            )
        )
    if inputs.acceptance_goal:
        verify = _AcceptanceGoalVerifier(
            session=session,
            project_dir=project,
            acceptance_file=acceptance_file,
            acceptance_sha256=acceptance_sha256,
            acceptance_command=inputs.acceptance_command,
            steps=steps,
            prompt_state=prompt_state,
            state=state,
        )
        capabilities.append(Goal(id="acceptance_goal", goal=ACCEPTANCE_GOAL_TEXT, verify=verify))
    return tuple(capabilities)
