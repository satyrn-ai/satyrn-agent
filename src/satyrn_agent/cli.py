"""Satyrn's explicit composition into ds4-py's agent command."""

from __future__ import annotations

import asyncio
import sys
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from ds4py import agent_cli
from ds4py.agent_composition import ConfiguredSession, PaxContributions
from ds4py.errors import Ds4pyError

from . import __version__
from .engine import SatyrnEngine
from .engine import open as open_satyrn
from .errors import ConfigurationError, SatyrnError
from .eval_events import emit_offload_evidence_on_run_start
from .settings import configure_parser, resolve_config, resolve_settings

if TYPE_CHECKING:
    import argparse
    from collections.abc import Sequence

    from ds4py.agent import AgentComponents
    from ds4py.agent_composition import EngineOpenOptions
    from ds4py.model import DS4Model
    from ds4py.runtime import AgentRuntime
    from ds4py.tui_commands import SlashCommandRegistry
    from pydantic_ai_pax.plugins import PluginHost

    from .capabilities.minimum_remediations import RuntimeInputs
    from .config import SatyrnConfig


class OpenEngine(Protocol):
    def __call__(  # noqa: PLR0913 - Mirror Satyrn's native-open options exactly.
        self,
        model: str | Path = "ds4flash.gguf",
        *,
        config: SatyrnConfig | None = None,
        ctx: int = 100_000,
        backend: str | None = None,
        think: int = 3,
        seed: int | None = None,
        threads: int = 0,
        lib: str | Path | None = None,
        interactive: bool = False,
        embedded_mtp: bool = False,
    ) -> SatyrnEngine: ...


class SatyrnAgentExtension:
    """Per-invocation Satyrn parser and settings hooks."""

    program = "satyrn-agent"

    def __init__(self, *, open_engine: OpenEngine | None = None) -> None:
        from .capabilities.workspace import install_workspace_runtime  # noqa: PLC0415 - Keep startup imports light.
        from .eval_events import install_eval_events  # noqa: PLC0415 - Keep startup imports light.

        install_eval_events()
        from .capabilities.minimum_remediations import install_runtime_inputs_hook  # noqa: PLC0415

        install_runtime_inputs_hook()
        install_workspace_runtime()
        self._open_engine = open_satyrn if open_engine is None else open_engine
        self._wrapper: SatyrnEngine | None = None
        self._runtime_inputs: RuntimeInputs | None = None

    def configure_parser(self, parser: argparse.ArgumentParser) -> None:
        configure_parser(parser)
        parser.add_argument(
            "--remediations",
            choices=("none", "minimum"),
            default="none",
            help="Select the deterministic remediation arm.",
        )
        parser.add_argument(
            "--no-context-files",
            action="store_true",
            help="Disable workspace AGENTS.md and CLAUDE.md instruction discovery.",
        )
        parser.add_argument(
            "--no-skills",
            action="store_true",
            help="Disable automatic skill discovery.",
        )
        parser.add_argument(
            "--skill",
            action="append",
            default=[],
            metavar="PATH",
            help="Load one explicit skill directory below the project directory.",
        )
        parser.add_argument(
            "--extension",
            action="append",
            default=[],
            metavar="PATH",
            help="Load one explicit Python capability extension below the project directory.",
        )
        parser.add_argument(
            "--system-prefix",
            default=None,
            help="Prepend text to the agent system instructions.",
        )
        parser.add_argument(
            "--tool-allowlist",
            default=None,
            metavar="NAMES",
            help="Expose only these comma-separated tools; the default keeps the profile tool set.",
        )
        parser.add_argument(
            "--compaction-keep-recent-tokens",
            default=None,
            metavar="N",
            help="Retain N recent tokens after automatic compaction; the default uses the ds4-py tail budget.",
        )
        parser.add_argument(
            "--record-model-profile",
            action="store_true",
            help="Record the effective model settings in configuration_effective; default off keeps the payload unchanged.",
        )
        parser.add_argument(
            "--completion-followups",
            action="store_true",
            help="Send capped Continue. prompts after empty replies or refused finishes; default off.",
        )
        parser.add_argument(
            "--require-verification",
            action="store_true",
            help="Send the agent back to verify edits before it finishes; default off.",
        )
        parser.add_argument(
            "--acceptance-goal",
            action="store_true",
            help="Require the declared acceptance check before accepting a final answer; default off.",
        )
        parser.add_argument(
            "--acceptance-file",
            default=None,
            metavar="PATH",
            help="The case-declared public acceptance check file below the project.",
        )
        parser.add_argument(
            "--acceptance-sha256",
            default=None,
            metavar="HEX",
            help="The approved SHA-256 digest of the acceptance check file.",
        )
        parser.add_argument(
            "--acceptance-command",
            action="append",
            default=[],
            metavar="TOKEN",
            help="One token of the case-declared acceptance command; repeat the flag.",
        )
        parser.add_argument(
            "--acceptance-manifest",
            default=None,
            metavar="PATH",
            help="The case-declared ordered public acceptance manifest file outside the workspace.",
        )
        parser.add_argument(
            "--acceptance-manifest-sha256",
            default=None,
            metavar="HEX",
            help="The approved SHA-256 digest of the ordered acceptance manifest.",
        )
        parser.add_argument(
            "--version",
            action="version",
            version=__version__,
            help="Print the satyrn-agent version and exit.",
        )

    def resolve_extension_config(self, args: argparse.Namespace, project_dir: Path) -> object:
        from .capabilities.acceptance import (  # noqa: PLC0415
            load_acceptance_manifest,
            validate_acceptance_declaration,
        )
        from .capabilities.minimum_remediations import RuntimeInputs, set_runtime_inputs  # noqa: PLC0415

        if args.compaction_keep_recent_tokens is not None and args.context_strategy == "rolling":
            raise ConfigurationError(
                "--compaction-keep-recent-tokens is supported only with --context-strategy compaction"
            )
        acceptance_command = tuple(args.acceptance_command)
        acceptance_policy = args.require_verification or args.acceptance_goal
        acceptance_declaration = (
            args.acceptance_file is not None or args.acceptance_sha256 is not None or bool(acceptance_command)
        )
        has_manifest = args.acceptance_manifest is not None or args.acceptance_manifest_sha256 is not None
        if has_manifest and acceptance_declaration:
            raise ConfigurationError(
                "--acceptance-manifest must not be combined with --acceptance-file, "
                "--acceptance-sha256, or --acceptance-command"
            )
        acceptance_steps = ()
        if has_manifest:
            if args.acceptance_manifest is None or args.acceptance_manifest_sha256 is None:
                raise ConfigurationError(
                    "acceptance manifest requires both --acceptance-manifest and --acceptance-manifest-sha256"
                )
            manifest_path = Path(args.acceptance_manifest)
            if not manifest_path.is_absolute():
                manifest_path = project_dir / manifest_path
            acceptance_steps = load_acceptance_manifest(
                manifest_path,
                approved_sha256=args.acceptance_manifest_sha256,
                project_dir=project_dir,
                expected_steps=_declared_prompt_count(args),
            )
        elif acceptance_policy or acceptance_declaration:
            validate_acceptance_declaration(
                project_dir,
                file=args.acceptance_file,
                sha256=args.acceptance_sha256,
                command=acceptance_command,
            )
        inputs = RuntimeInputs(
            minimum_remediations=args.remediations == "minimum",
            context_files=not args.no_context_files,
            skills=not args.no_skills,
            skill_paths=tuple(args.skill),
            extension_paths=tuple(args.extension),
            system_prefix=args.system_prefix,
            tool_allowlist=_tool_allowlist(args.tool_allowlist),
            compaction_keep_recent_tokens=_keep_recent_tokens(args.compaction_keep_recent_tokens),
            record_model_profile=args.record_model_profile,
            completion_followups=args.completion_followups,
            require_verification=args.require_verification,
            acceptance_goal=args.acceptance_goal,
            acceptance_file=args.acceptance_file,
            acceptance_sha256=args.acceptance_sha256,
            acceptance_command=acceptance_command,
            acceptance_manifest_sha256=(args.acceptance_manifest_sha256 if has_manifest else None),
            acceptance_steps=acceptance_steps,
        )
        self._runtime_inputs = inputs
        set_runtime_inputs(inputs)
        return resolve_settings(args, project_dir)

    def compose_capabilities(
        self,
        model: DS4Model,
        project_dir: Path,
        components: AgentComponents,
    ) -> AgentComponents:
        from .capabilities.minimum_remediations import (  # noqa: PLC0415
            RuntimeInputs,
            apply_runtime_inputs,
            emit_runtime_evidence,
        )

        inputs = self._runtime_inputs
        if not isinstance(inputs, RuntimeInputs):
            inputs = RuntimeInputs()
        result = apply_runtime_inputs(model, project_dir, components, inputs)
        emit_runtime_evidence(model.session, inputs, result, model=model)
        return result

    def open_session(
        self,
        options: EngineOpenOptions,
        project_dir: Path,
        extension_config: object,
    ) -> ConfiguredSession:
        config = resolve_config(options, extension_config)
        wrapper = self._open_engine(
            options.model,
            config=config,
            ctx=options.ctx,
            backend=options.backend,
            think=options.think,
            seed=options.seed,
            threads=options.threads,
            lib=options.lib,
            interactive=options.interactive,
            embedded_mtp=options.mtp,
        )
        self._wrapper = wrapper
        try:
            wrapper.configure_sampling(options)
            session = wrapper.session()
            emit_offload_evidence_on_run_start(session, backend=wrapper.backend, model=wrapper.model_name)
        except BaseException:
            wrapper.close()
            raise
        return ConfiguredSession(
            session=session,
            sampling=wrapper.sampling_defaults,
            close=wrapper.close,
            sampling_provider=lambda: wrapper.sampling_defaults,
        )

    def configure_commands(self, registry: SlashCommandRegistry, runtime: AgentRuntime) -> None:
        if self._wrapper is not None:
            self._wrapper.controller.configure_commands(registry)

    def configure_pax(self, host: PluginHost, runtime: AgentRuntime) -> PaxContributions:
        from .pax import pax_contributions  # noqa: PLC0415 - Keep Pax imports out of stock CLI startup.

        if self._wrapper is None:
            return PaxContributions()
        return pax_contributions(self._wrapper.controller)

    def before_identity_change(self) -> None:
        if self._wrapper is not None:
            self._wrapper.controller.before_identity_change()

    def after_identity_change(self) -> None:
        if self._wrapper is not None:
            self._wrapper.controller.after_identity_change()


def _declared_prompt_count(args: argparse.Namespace) -> int | None:
    """Return the prompt count of one invocation, or None when it is not known."""
    sequence_file = getattr(args, "prompt_sequence_file", None)
    if sequence_file is not None:
        from ds4py.agent_cli import _read_prompt_sequence  # noqa: PLC0415

        return len(_read_prompt_sequence(Path(sequence_file)))
    if getattr(args, "prompt", None) is not None or getattr(args, "prompt_file", None) is not None:
        return 1
    return None


def _keep_recent_tokens(value: str | None) -> int | None:
    if value is None:
        return None
    try:
        number = int(value)
    except ValueError as error:
        raise ConfigurationError("--compaction-keep-recent-tokens must be a positive integer") from error
    if number < 1:
        raise ConfigurationError("--compaction-keep-recent-tokens must be a positive integer")
    return number


def _tool_allowlist(value: str | None) -> tuple[str, ...] | None:
    if value is None:
        return None
    names = tuple(name.strip() for name in value.split(","))
    if any(not name for name in names):
        raise ConfigurationError("--tool-allowlist must name non-empty comma-separated tools")
    if len(set(names)) != len(names):
        raise ConfigurationError("--tool-allowlist must not repeat a tool name")
    return names


def _run_pax(
    args: argparse.Namespace,
    *,
    extension: SatyrnAgentExtension | None,
    argv: Sequence[str],
    acp: bool = False,
) -> int:
    """Launch PAX through Satyrn's branded entrypoint with ds4-py's validation."""
    if find_spec("pydantic_ai_pax") is None:
        raise Ds4pyError("pydantic-ai-pax not found; install ds4py with the agent extra")
    from .pax_launcher import run_pax  # noqa: PLC0415 - Keep PAX imports out of stock CLI startup.

    if acp:
        return run_pax(args, extension=extension, argv=argv, acp=True)
    return run_pax(args, extension=extension, argv=argv)


def _run_completion_followups(
    args: argparse.Namespace,
    *,
    extension: SatyrnAgentExtension,
    project_dir: Path,
) -> int:
    from contextlib import nullcontext  # noqa: PLC0415

    from ds4py.engine.prefix import load_prefix  # noqa: PLC0415
    from ds4py.prefill_trace import PrefillTraceWriter  # noqa: PLC0415

    from .completion_followups import run_with_completion_followups  # noqa: PLC0415

    prompt = args.prompt
    if args.prompt_file is not None:
        prompt = args.prompt_file.read_bytes().decode("utf-8")
    if prompt is None:
        raise Ds4pyError("--completion-followups requires --prompt or --prompt-file")
    extension_config = extension.resolve_extension_config(args, project_dir)
    with agent_cli.open_runtime(
        args,
        project_dir,
        read_only=args.read_only,
        extension=extension,
        extension_config=extension_config,
    ) as runtime:
        if args.prefix_file is not None:
            runtime.load_prefix(load_prefix(args.prefix_file))
        trace = (
            PrefillTraceWriter(
                runtime.model.session,
                args.trace,
                think=runtime.model.session.engine.think,
            )
            if args.trace is not None
            else nullcontext()
        )
        with trace:
            return asyncio.run(run_with_completion_followups(runtime, (prompt,), program=extension.program))


def _validate_completion_followups(args: argparse.Namespace) -> None:
    if args.completion_followups and args.ui == "pax":
        raise Ds4pyError("--completion-followups is not supported with --ui pax")
    if args.completion_followups and not args.non_interactive:
        raise Ds4pyError("--completion-followups requires --non-interactive")


def main(argv: list[str] | None = None, *, extension: SatyrnAgentExtension | None = None) -> int:
    """Run ds4-py's canonical agent driver with one Satyrn extension."""
    active = SatyrnAgentExtension() if extension is None else extension
    arguments = list(sys.argv[1:] if argv is None else argv)
    acp = bool(arguments) and arguments[0] == "acp"
    if acp:
        arguments = arguments[1:]
    arg_parser = agent_cli.parser(active)
    args = arg_parser.parse_args(arguments)
    if args.prompt_sequence_file is not None and not args.non_interactive:
        arg_parser.error("--prompt-sequence-file requires --non-interactive")
    if args.non_interactive and args.prompt is None and args.prompt_file is None and args.prompt_sequence_file is None:
        arg_parser.error("--non-interactive requires --prompt, --prompt-file, or --prompt-sequence-file")
    project_dir = Path.cwd()
    try:
        _validate_completion_followups(args)
        if acp:
            args.ui = "pax"
            return _run_pax(args, extension=active, argv=arguments, acp=True)
        if args.ui == "pax":
            return _run_pax(args, extension=active, argv=arguments)
        if args.completion_followups:
            return _run_completion_followups(args, extension=active, project_dir=project_dir)
        extension_config = active.resolve_extension_config(args, project_dir)
        return agent_cli.command(
            args,
            extension=active,
            extension_config=extension_config,
            project_dir=project_dir,
        )
    except (Ds4pyError, SatyrnError, OSError, UnicodeError, ValueError) as error:
        print(f"{active.program}: {error}", file=sys.stderr)
        return 1


__all__ = ["SatyrnAgentExtension", "main", "resolve_config"]
