"""Minimum deterministic remediations for Satyrn Agent eval arms."""

from __future__ import annotations

import hashlib
import importlib.util
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability, ModelInstructions
from pydantic_ai_harness import RepoContext, Skills
from pydantic_ai_harness.guardrails import GuardrailResult, ToolCallInfo, ToolGuardrail

from satyrn_agent.capabilities.acceptance import (
    GOAL_OUTPUT_RETRIES,
    AcceptanceStep,
    acceptance_capabilities,
    acceptance_configuration,
)
from satyrn_agent.capabilities.recent_context import RecentContextCompaction
from satyrn_agent.capabilities.tool_allowlist import ToolAllowlist
from satyrn_agent.completion_followups import completion_followups_payload
from satyrn_agent.errors import ConfigurationError

if TYPE_CHECKING:
    from ds4py import Session
    from ds4py.agent import AgentComponents
    from ds4py.agent_composition import ToolProfile
    from ds4py.capabilities.context import ContextComposition
    from ds4py.model import DS4Model
    from pydantic_ai_harness.ask_user import Answerer as QuestionAnswerer
    from pydantic_ai_harness.guardrails import ToolGuardrailFunc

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


@dataclass(frozen=True, slots=True)
class RuntimeInputs:
    """Inputs and discovery policy for one Satyrn Agent runtime."""

    minimum_remediations: bool = False
    context_files: bool = True
    skills: bool = True
    skill_paths: tuple[str, ...] = ()
    extension_paths: tuple[str, ...] = ()
    system_prefix: str | None = None
    tool_allowlist: tuple[str, ...] | None = None
    compaction_keep_recent_tokens: int | None = None
    record_model_profile: bool = False
    completion_followups: bool = False
    require_verification: bool = False
    acceptance_goal: bool = False
    acceptance_file: str | None = None
    acceptance_sha256: str | None = None
    acceptance_command: tuple[str, ...] = ()
    acceptance_manifest_sha256: str | None = None
    acceptance_steps: tuple[AcceptanceStep, ...] = ()


from contextvars import ContextVar

_RUNTIME_INPUTS: ContextVar[RuntimeInputs | None] = ContextVar("satyrn_runtime_inputs", default=None)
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
        if timeout is not None and timeout > SHELL_TIMEOUT_SECONDS:
            return GuardrailResult.replace({**call.args, "timeout": SHELL_TIMEOUT_SECONDS})
    return GuardrailResult.allow()


def _event_guard(session: Session | None) -> ToolGuardrailFunc[object]:
    """Return a guard that emits one intervention event when it acts."""
    if session is None:
        return guard_minimum_remediations

    def guarded(call: ToolCallInfo) -> GuardrailResult:
        verdict = guard_minimum_remediations(call)
        if verdict.action == "block":
            session.emit(
                "guardrail_block",
                guardrail="minimum_remediations_guard",
                tool=call.name,
                reason=verdict.message or "",
            )
        elif verdict.action == "replace":
            replacement = verdict.replacement if isinstance(verdict.replacement, dict) else {}
            fields = sorted(str(key) for key in replacement if replacement.get(key) != call.args.get(key))
            session.emit(
                "guardrail_replace",
                guardrail="minimum_remediations_guard",
                tool=call.name,
                fields=fields,
                intervention="timeout_replace" if "timeout" in fields else "arguments_replace",
            )
        return verdict

    return guarded


def minimum_remediation_capabilities(
    session: Session | None = None,
) -> tuple[AbstractCapability[object], ...]:
    """Return the prompt and tool guardrail capabilities for the minimum arm."""
    instructions = ModelInstructions(instructions={"*": MINIMUM_PROMPT}, id="minimum_remediations")
    guard = ToolGuardrail(guard=_event_guard(session), id="minimum_remediations_guard")
    return (instructions, guard)


def set_runtime_inputs(inputs: RuntimeInputs) -> None:
    """Select inputs for the legacy fallback hook when the ds4-py seam is absent."""
    if _supports_capability_hook():
        return
    _RUNTIME_INPUTS.set(inputs)


def _supports_capability_hook() -> bool:
    """Return whether the installed ds4-py exposes the composition seam."""
    import ds4py.agent_composition as composition  # noqa: PLC0415

    return hasattr(composition, "CapabilityAgentExtension")


def _resolve_inside_project(project_dir: Path, value: str, label: str) -> Path:
    """Resolve a declared input below the project directory and require it to exist."""
    raw = Path(value)
    if raw.is_absolute():
        raise ConfigurationError(f"{label} path must be relative to the project: {value}")
    resolved = (project_dir / raw).resolve()
    root = project_dir.resolve()
    if not resolved.is_relative_to(root):
        raise ConfigurationError(f"{label} path leaves the project: {value}")
    if not resolved.exists():
        raise ConfigurationError(f"{label} path does not exist: {value}")
    return resolved


def _load_extension_capabilities(project_dir: Path, value: str) -> tuple[AbstractCapability[object], ...]:
    """Load one explicit project extension file that exports capabilities(project_dir)."""
    path = _resolve_inside_project(project_dir, value, "extension")
    if not path.is_file() or path.suffix != ".py":
        raise ConfigurationError(f"extension path must be a Python file: {value}")
    module_name = f"_satyrn_extension_{hashlib.sha256(str(path).encode()).hexdigest()[:16]}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ConfigurationError(f"extension path cannot be loaded: {value}")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as error:
        raise ConfigurationError(f"extension file failed to load: {value}: {error}") from error
    factory = getattr(module, "capabilities", None)
    if not callable(factory):
        raise ConfigurationError(f"extension file must define capabilities(project_dir): {value}")
    try:
        loaded = factory(project_dir)
    except Exception as error:
        raise ConfigurationError(f"extension file failed to load: {value}: {error}") from error
    if not isinstance(loaded, Sequence) or isinstance(loaded, str | bytes):
        raise ConfigurationError(f"extension capabilities() must return a sequence: {value}")
    capabilities: list[AbstractCapability[object]] = []
    for item in loaded:
        if not isinstance(item, AbstractCapability):
            raise ConfigurationError(f"extension capabilities() must return capabilities: {value}")
        capabilities.append(item)
    return tuple(capabilities)


def _acceptance_requested(inputs: RuntimeInputs) -> bool:
    """Return whether one arm selects the acceptance verification policy."""
    return inputs.require_verification or inputs.acceptance_goal


def _apply_acceptance_policy(
    model: DS4Model,
    project: Path,
    inputs: RuntimeInputs,
    all_components: list[AbstractCapability[object]],
    hosted_components: list[AbstractCapability[object]],
) -> None:
    """Append the acceptance gate capabilities when one policy flag is on."""
    if not _acceptance_requested(inputs):
        return
    acceptance = acceptance_capabilities(model.session, project, inputs)
    all_components.extend(acceptance)
    hosted_components.extend(acceptance)


def _inputs_changed(inputs: RuntimeInputs) -> bool:
    """Return whether one runtime input value changes the default composition."""
    return bool(
        inputs.minimum_remediations
        or not inputs.context_files
        or not inputs.skills
        or inputs.skill_paths
        or inputs.extension_paths
        or inputs.system_prefix is not None
        or inputs.tool_allowlist is not None
        or inputs.compaction_keep_recent_tokens is not None
        or _acceptance_requested(inputs)
    )


def _build_agent(
    model: DS4Model,
    capabilities: list[AbstractCapability[object]],
    instructions: str,
    inputs: RuntimeInputs,
) -> Agent[object, str]:
    """Build the one agent with the configured output retry budget."""
    if inputs.acceptance_goal:
        return Agent(
            model,
            capabilities=capabilities,
            instructions=instructions,
            retries={"output": GOAL_OUTPUT_RETRIES},
        )
    return Agent(model, capabilities=capabilities, instructions=instructions)


def apply_runtime_inputs(
    model: DS4Model,
    project_dir: str | Path,
    components: AgentComponents,
    inputs: RuntimeInputs,
) -> AgentComponents:
    """Apply inputs, discovery policy, and remediation capabilities to one runtime."""
    project = Path(project_dir)
    if not _inputs_changed(inputs):
        return components
    all_components = list(components.components)
    hosted_components = list(components.hosted_components)
    if not inputs.context_files:
        all_components = [item for item in all_components if not isinstance(item, RepoContext)]
        hosted_components = [item for item in hosted_components if not isinstance(item, RepoContext)]
    if not inputs.skills:
        all_components = [item for item in all_components if not isinstance(item, Skills)]
        hosted_components = [item for item in hosted_components if not isinstance(item, Skills)]
    if inputs.skill_paths:
        skill_paths = tuple(_resolve_inside_project(project, value, "skill") for value in inputs.skill_paths)
        if any(not path.is_dir() for path in skill_paths):
            raise ConfigurationError("skill path must be a directory")
        extra_skills = Skills(directories=skill_paths, missing_directories="error")
        all_components.append(extra_skills)
        hosted_components.append(extra_skills)
    if inputs.extension_paths:
        for value in inputs.extension_paths:
            extra_extension = _load_extension_capabilities(project, value)
            all_components.extend(extra_extension)
            hosted_components.extend(extra_extension)
    if inputs.minimum_remediations:
        extra = minimum_remediation_capabilities(model.session)
        all_components.extend(extra)
        hosted_components.extend(extra)
    if inputs.tool_allowlist is not None:
        allowlist = ToolAllowlist(allowed=inputs.tool_allowlist)
        all_components.append(allowlist)
        hosted_components.append(allowlist)
    if inputs.compaction_keep_recent_tokens is not None:
        if inputs.compaction_keep_recent_tokens >= model.binder.session.engine.config.ctx:
            raise ConfigurationError("--compaction-keep-recent-tokens must be smaller than the context window")
        old_compactor = components.compactor
        compactor = RecentContextCompaction(model.binder, keep_recent_tokens=inputs.compaction_keep_recent_tokens)
        all_components = [compactor if item is old_compactor else item for item in all_components]
        hosted_components = [compactor if item is old_compactor else item for item in hosted_components]
        components.compactor = compactor
        model.context_owner = compactor
    _apply_acceptance_policy(model, project, inputs, all_components, hosted_components)
    instructions = components.instructions
    if inputs.system_prefix is not None:
        instructions = f"{inputs.system_prefix}\n\n{instructions}"
    components.components = all_components
    components.hosted_components = hosted_components
    components.instructions = instructions
    components.agent = _build_agent(model, all_components, instructions, inputs)
    return components


def _capability_identifier(capability: AbstractCapability[object]) -> str:
    """Return a stable identifier for one registered capability."""
    identifier = getattr(capability, "id", None)
    if isinstance(identifier, str) and identifier:
        return identifier
    return type(capability).__name__


_THINK_LEVEL_OFFSET = 1000
_CUSTOM_THINK_LEVEL_MIN = _THINK_LEVEL_OFFSET + 1


def _thinking_text(think: int) -> str:
    """Return the stable public name of one resolved think mode."""
    from ds4py import ThinkMode  # noqa: PLC0415 - Keep ds4-py imports at the runtime boundary.

    names = {
        int(ThinkMode.NONE): "off",
        int(ThinkMode.LOW): "low",
        int(ThinkMode.MEDIUM): "medium",
        int(ThinkMode.HIGH): "high",
        int(ThinkMode.MAX): "max",
    }
    if think in names:
        return names[think]
    if think >= _CUSTOM_THINK_LEVEL_MIN:
        return f"level-{think - _THINK_LEVEL_OFFSET}"
    return f"mode-{think}"


def _effective_model_profile(model: DS4Model) -> dict[str, object]:
    """Return the model settings that the opened engine and sampling owner use."""
    sampling = model.sampling
    engine = model.session.engine
    return {
        "context_window": engine.config.ctx,
        "max_output_tokens": model.max_tokens,
        "seed": sampling.seed,
        "temperature": sampling.temperature,
        "top_p": sampling.top_p,
        "top_k": sampling.top_k,
        "min_p": sampling.min_p,
        "presence_penalty": sampling.presence_penalty,
        "thinking": _thinking_text(engine.think),
    }


def emit_runtime_evidence(
    session: Session,
    inputs: RuntimeInputs,
    components: AgentComponents,
    *,
    model: DS4Model | None = None,
) -> None:
    """Emit the effective configuration and capability registration evidence."""
    configuration: dict[str, object] = {
        "remediations": "minimum" if inputs.minimum_remediations else "none",
        "context_files": inputs.context_files,
        "skills": inputs.skills,
        "skill_paths": list(inputs.skill_paths),
        "extension_paths": list(inputs.extension_paths),
    }
    if inputs.tool_allowlist is not None:
        configuration["tool_allowlist"] = list(inputs.tool_allowlist)
    if inputs.compaction_keep_recent_tokens is not None:
        configuration["compaction_keep_recent_tokens"] = inputs.compaction_keep_recent_tokens
    if inputs.record_model_profile and model is not None:
        configuration["model_profile"] = _effective_model_profile(model)
    if inputs.completion_followups:
        configuration["completion_followups"] = completion_followups_payload()
    if _acceptance_requested(inputs):
        configuration["acceptance_verification"] = acceptance_configuration(inputs)
    session.emit("configuration_effective", **configuration)
    hosted_ids = {id(item) for item in components.hosted_components}
    for capability in components.components:
        session.emit(
            "capability_registered",
            capability=_capability_identifier(capability),
            capability_type=type(capability).__name__,
            hosted=id(capability) in hosted_ids,
        )


def install_runtime_inputs_hook() -> None:
    """Install the fallback hook only when ds4-py lacks the supported seam."""
    global _HOOK_INSTALLED  # noqa: PLW0603 - Install one fallback hook process-wide.
    if _HOOK_INSTALLED or _supports_capability_hook():
        return
    import ds4py.runtime as runtime_module  # noqa: PLC0415 - Install once behind the CLI selector.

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
        inputs = _RUNTIME_INPUTS.get() or RuntimeInputs()
        _RUNTIME_INPUTS.set(None)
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
        components = apply_runtime_inputs(model, project_dir, components, inputs)
        emit_runtime_evidence(model.session, inputs, components, model=model)
        return components

    runtime_module.__dict__["build_agent_components"] = build
