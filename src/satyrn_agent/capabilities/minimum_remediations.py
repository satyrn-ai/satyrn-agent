"""Minimum deterministic remediations for Satyrn Agent eval arms."""

from __future__ import annotations

import re
from contextvars import ContextVar
from typing import TYPE_CHECKING

from pydantic_ai import Agent
from pydantic_ai.capabilities import ModelInstructions
from pydantic_ai_harness.guardrails import GuardrailResult, ToolCallInfo, ToolGuardrail

if TYPE_CHECKING:
    from pathlib import Path

    from ds4py.agent import AgentComponents
    from ds4py.agent_composition import ToolProfile
    from ds4py.capabilities.context import ContextComposition
    from ds4py.model import DS4Model
    from pydantic_ai.capabilities import AbstractCapability
    from pydantic_ai_harness.ask_user import Answerer as QuestionAnswerer

MINIMUM_PROMPT = (
    "You are an experienced, meticulous python developer working in a spec driven paradigm.\n\n"
    "Read the project's own spec or notes for where each file and route belongs, and create "
    "files at exactly those paths — do not invent your own layout.\n\n"
    "Before you finish, check that every requirement the spec lists is present in your code, and "
    "run the project's own tests to confirm — do not finish while a requirement is unimplemented "
    "or a test you can run is failing. Reading the files is not verification; run them."
)

SHELL_TIMEOUT_SECONDS = 60.0

_SHELL_TOOLS = frozenset({"bash", "run_command"})
_SERVER_TOOLS = _SHELL_TOOLS | {"start_command"}
_READONLY_FIRST = re.compile(
    r"^\s*(grep|rg|cat|less|more|head|tail|echo|printf|find|ls|awk|sed|sort|uniq|wc|diff|which|type|git)\b"
)
_SERVER_START = re.compile(
    r"\bflask\s+run\b|\bmanage\.py\s+runserver\b|\bfastapi\s+(?:dev|run)\b|\brails\s+server\b|"
    r"\bnpm\s+(?:start|run\s+dev)\b|"
    r"\bpython\d?(?:\.\d+)?\s+-m\s+(?:http\.server|flask|uvicorn|gunicorn|hypercorn|daphne|waitress)\b|"
    r"(?:^|[|;&(]|\b(?:nohup|time|exec|env|xargs)\s+|\b(?:uv|poetry|pdm|rye|hatch|pipenv)\s+run\b(?:\s+--?\S+)*\s+)\s*"
    r"(?:uvicorn|gunicorn|hypercorn|daphne|waitress-serve)\b|"
    r"\bpython\d?(?:\.\d+)?\s+(?:-[\w-]+\s+)*(?:[\w.-]+\/)*(?:app|main|server|serve|asgi|wsgi)\.py\b"
)
_HTTP_CLIENT_LEAD = re.compile(
    r"(?:^|[|;&(]|\b(?:nohup|time|exec|env|watch|sudo|xargs)\s+)\s*(?:curl|wget|xh|https?)\b"
)
_LOCAL_HOST = re.compile(r"\b(?:localhost|127\.0\.0\.1|0\.0\.0\.0)\b|\[::1\]|(?:^|[^:\w])::1\b")

_SERVER_REFUSAL = (
    "Do not start a server to test this. A live server — foreground or background — forks a process "
    "that disagrees with the in-process test client and sends the run into a debugging spiral it never "
    "exits. Exercise the app the way the tests do, in process: "
    "`from starlette.testclient import TestClient; client = TestClient(app)`. "
    "To read a redirect's status code instead of the page it lands on, build the client with "
    "`TestClient(app, follow_redirects=False)` and check `response.status_code`."
)
_PROBE_REFUSAL = (
    "Do not curl a local server. Probing a live server is the debugging spiral that hangs the run; the "
    "server you would curl disagrees with the in-process test client anyway. Exercise the endpoint in "
    'process instead: `from starlette.testclient import TestClient; TestClient(app).get("/...")`, and '
    "`TestClient(app, follow_redirects=False)` to read a redirect's status code."
)

_REMEDIATION_ARM: ContextVar[bool] = ContextVar("satyrn_minimum_remediation_arm", default=False)
_HOOK_INSTALLED = False


def is_server_start(command: str | None) -> bool:
    """Return whether a shell command starts a live server in any form."""
    if command is None or _READONLY_FIRST.search(command):
        return False
    return bool(_SERVER_START.search(command))


def is_local_http_probe(command: str | None) -> bool:
    """Return whether a shell command probes a local HTTP server."""
    if command is None or _READONLY_FIRST.search(command):
        return False
    return bool(_HTTP_CLIENT_LEAD.search(command) and _LOCAL_HOST.search(command))


def _command(call: ToolCallInfo) -> str | None:
    command = call.args.get("command")
    return command if isinstance(command, str) else None


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def guard_minimum_remediations(call: ToolCallInfo) -> GuardrailResult:
    """Block live-server spirals and bound shell timeouts deterministically."""
    command = _command(call)
    if call.name in _SERVER_TOOLS and is_server_start(command):
        return GuardrailResult.block(_SERVER_REFUSAL)
    if call.name in _SHELL_TOOLS and is_local_http_probe(command):
        return GuardrailResult.block(_PROBE_REFUSAL)
    if call.name in _SHELL_TOOLS:
        timeout = _number(call.args.get("timeout"))
        if timeout is None or timeout > SHELL_TIMEOUT_SECONDS:
            return GuardrailResult.replace({**call.args, "timeout": SHELL_TIMEOUT_SECONDS})
    return GuardrailResult.allow()


def minimum_remediation_capabilities() -> tuple[AbstractCapability[object], ...]:
    """Return the prompt and tool guardrail capabilities for the minimum arm."""
    instructions = ModelInstructions(instructions={"*": MINIMUM_PROMPT}, id="minimum_remediations")
    guard = ToolGuardrail(guard=guard_minimum_remediations, id="minimum_remediations_guard")
    return (instructions, guard)


def set_minimum_remediation_arm(*, enabled: bool) -> None:
    """Select whether the next runtime composition installs the minimum arm."""
    _REMEDIATION_ARM.set(enabled)


def install_minimum_remediations_hook() -> None:
    """Add the minimum capabilities to one runtime when the arm is selected."""
    global _HOOK_INSTALLED  # noqa: PLW0603 - Install one process-wide composition hook.
    import ds4py.runtime as runtime_module  # noqa: PLC0415 - Install once behind the CLI selector.

    if _HOOK_INSTALLED:
        return
    _HOOK_INSTALLED = True
    original = runtime_module.build_agent_components

    def build(  # noqa: PLR0913 - Mirror ds4-py's composition boundary.
        model: DS4Model,
        project_dir: str | Path,
        *,
        read_only: bool = False,
        system: str | None = None,
        interactive: bool = False,
        question_answerer: QuestionAnswerer | None = None,
        session_dir: str | Path | None = None,
        context: ContextComposition | None = None,
        tool_profile: ToolProfile = "auto",
    ) -> AgentComponents:
        enabled = _REMEDIATION_ARM.get()
        _REMEDIATION_ARM.set(False)
        components = original(
            model,
            project_dir,
            read_only=read_only,
            system=system,
            interactive=interactive,
            question_answerer=question_answerer,
            session_dir=session_dir,
            context=context,
            tool_profile=tool_profile,
        )
        if not enabled:
            return components
        extra = minimum_remediation_capabilities()
        all_components = [*components.components, *extra]
        components.components = all_components
        components.hosted_components = [*components.hosted_components, *extra]
        components.agent = Agent(model, capabilities=all_components, instructions=components.instructions)
        return components

    runtime_module.__dict__["build_agent_components"] = build
