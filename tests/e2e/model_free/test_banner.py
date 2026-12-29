"""Satyrn startup artwork rendering contracts."""

from __future__ import annotations

import argparse
import importlib
import re
import runpy
import subprocess
from collections.abc import Sequence
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from ds4py import pax_launcher as upstream_pax_launcher
from ds4py.agent_composition import AgentExtension
from pydantic_ai_pax import __main__ as pax_main_module
from pydantic_ai_pax.ui.rendering import theme, welcome
from rich.console import Console

from satyrn_agent.banner import print_banner

_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_ART_ROW_WIDTHS = [94, 85, 92, 95, 95, 95, 95, 95, 95, 67, 95, 93]


def _render(width: int, *, background: str = "#000000", no_color: bool | None = None) -> str:
    stream = StringIO()
    console = Console(
        file=stream,
        width=width,
        force_terminal=True,
        color_system="truecolor",
        no_color=no_color,
    )
    with theme.use(lambda: "default", background=background):
        print_banner(console)
    return stream.getvalue()


def _visible_lines(output: str) -> list[str]:
    return _ANSI.sub("", output).splitlines()


@pytest.mark.parametrize("width", [80, 94])
def test_narrow_terminal_uses_plain_satyrn_fallback(width: int) -> None:
    """A wrong full-art threshold would wrap the banner on narrow terminals."""
    output = _render(width, no_color=True)

    assert _visible_lines(output) == ["SATYRN"]
    assert "38;2" not in output


@pytest.mark.parametrize("width", [95, 120, 160])
def test_full_artwork_keeps_approved_geometry_without_wrapping(width: int) -> None:
    """Width-dependent cropping, stretching, or wrapping would change these rows."""
    lines = _visible_lines(_render(width))

    assert [len(line) for line in lines] == _ART_ROW_WIDTHS
    joined = "\n".join(lines)
    for glyph in ("⣿", "⠠", "●", "✦"):
        assert glyph in joined


def test_light_background_selects_light_colors_without_changing_artwork() -> None:
    """Using one ANSI sample for both backgrounds would break light terminals."""
    dark = _render(95)
    light = _render(95, background="#FFFFFF")

    assert _visible_lines(light) == _visible_lines(dark)
    assert "\x1b[38;2;239;228;210m" in dark
    assert "\x1b[38;2;56;51;48m" in light
    assert "\x1b[38;2;239;228;210m" not in light
    assert "\x1b[38;2;56;51;48m" not in dark


def test_no_color_environment_preserves_unicode_artwork_without_escapes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Writing raw ANSI artwork directly would bypass the terminal color policy."""
    monkeypatch.setenv("NO_COLOR", "1")

    output = _render(95)

    assert "\x1b" not in output
    assert [len(line) for line in output.splitlines()] == _ART_ROW_WIDTHS
    assert "⣿" in output


def test_pax_entrypoint_installs_renderer_before_normal_main(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patching a different PAX module would leave the stock banner in place."""
    stream = StringIO()
    console = Console(file=stream, width=80, no_color=True)

    def fake_pax_main() -> None:
        welcome.print_banner(console)

    monkeypatch.setattr(pax_main_module, "main", fake_pax_main)
    previous = welcome.print_banner
    try:
        runpy.run_module("satyrn_agent.pax_entrypoint", run_name="__main__")
    finally:
        welcome.print_banner = previous

    assert stream.getvalue() == "SATYRN\n"


def test_pax_entrypoint_normal_import_does_not_start_pax(monkeypatch: pytest.MonkeyPatch) -> None:
    """Importing the entrypoint for tooling must not install branding or start PAX."""
    previous = welcome.print_banner

    def unexpected_pax_main() -> None:
        raise AssertionError("PAX main ran during a normal import")

    monkeypatch.setattr(pax_main_module, "main", unexpected_pax_main)

    importlib.import_module("satyrn_agent.pax_entrypoint")

    assert welcome.print_banner is previous


def test_pax_launcher_substitutes_only_entrypoint_and_restores_subprocess(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Changing another command argument or leaking the facade would alter PAX behavior."""
    from satyrn_agent import pax_launcher
    from satyrn_agent.cli import SatyrnAgentExtension

    calls: list[tuple[list[str], dict[str, str]]] = []
    process = object()
    environment = {"DS4_PAX_HOME": "/tmp/pax-home"}

    def fake_popen(command: list[str], *, env: dict[str, str]) -> object:
        calls.append((command, env))
        return process

    original = SimpleNamespace(Popen=fake_popen, TimeoutExpired=subprocess.TimeoutExpired)
    monkeypatch.setattr(upstream_pax_launcher, "subprocess", original)
    args = argparse.Namespace()
    extension = SatyrnAgentExtension()

    def fake_run_pax(
        received_args: argparse.Namespace,
        *,
        extension: AgentExtension | None = None,
        argv: Sequence[str] = (),
    ) -> int:
        assert received_args is args
        assert extension is not None
        assert tuple(argv) == ("--ui", "pax", "--read-only")
        assert (
            upstream_pax_launcher.subprocess.Popen(
                ["python", "-m", "ds4py.pax_entrypoint", "--minimal"], env=environment
            )
            is process
        )
        return 23

    monkeypatch.setattr(upstream_pax_launcher, "run_pax", fake_run_pax)

    result = pax_launcher.run_pax(args, extension=extension, argv=["--ui", "pax", "--read-only"])

    assert result == 23
    assert calls == [(["python", "-m", "satyrn_agent.pax_entrypoint", "--minimal"], environment)]
    assert calls[0][1] is environment
    assert upstream_pax_launcher.subprocess is original


def test_pax_launcher_execs_the_headless_child_in_place(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Headless Pax replaces the parent process so /proc/self names the engine process."""
    from satyrn_agent import pax_launcher

    calls: list[tuple[list[str], dict[str, str]]] = []

    def fake_execvpe(file: str, argv: list[str], env: dict[str, str]) -> None:
        del file
        calls.append((argv, env))
        raise RuntimeError("exec seen")

    monkeypatch.setattr(pax_launcher.os, "execvpe", fake_execvpe)
    original = SimpleNamespace(Popen=Mock(), TimeoutExpired=subprocess.TimeoutExpired)
    monkeypatch.setattr(upstream_pax_launcher, "subprocess", original)
    environment = {"DS4_PAX_HOME": "/tmp/pax-home"}
    args = argparse.Namespace(non_interactive=True)

    def fake_run_pax(
        received_args: argparse.Namespace,
        *,
        extension: AgentExtension | None = None,
        argv: Sequence[str] = (),
    ) -> int:
        del received_args, extension, argv
        upstream_pax_launcher.subprocess.Popen(
            ["python", "-m", "ds4py.pax_entrypoint", "--minimal"],
            env=environment,
        )
        raise AssertionError("Popen returned instead of exec")

    monkeypatch.setattr(upstream_pax_launcher, "run_pax", fake_run_pax)

    with pytest.raises(RuntimeError, match="exec seen"):
        pax_launcher.run_pax(args)

    assert calls == [
        (
            ["python", "-m", "satyrn_agent.pax_entrypoint", "--minimal"],
            environment,
        )
    ]
    assert calls[0][1] is environment
    assert upstream_pax_launcher.subprocess is original


def test_pax_launcher_reports_os_execvpe_returning(monkeypatch: pytest.MonkeyPatch) -> None:
    """A returning execvpe must fail loudly instead of continuing in the parent."""
    from satyrn_agent import pax_launcher

    calls: list[list[str]] = []

    def fake_execvpe(file: str, argv: list[str], env: dict[str, str]) -> None:
        del file, env
        calls.append(argv)

    monkeypatch.setattr(pax_launcher.os, "execvpe", fake_execvpe)
    original = SimpleNamespace(Popen=Mock(), TimeoutExpired=subprocess.TimeoutExpired)
    monkeypatch.setattr(upstream_pax_launcher, "subprocess", original)
    environment = {"DS4_PAX_HOME": "/tmp/pax-home"}

    def fake_run_pax(
        received_args: argparse.Namespace,
        *,
        extension: AgentExtension | None = None,
        argv: Sequence[str] = (),
    ) -> int:
        del received_args, extension, argv
        upstream_pax_launcher.subprocess.Popen(
            ["python", "-m", "ds4py.pax_entrypoint", "--minimal"],
            env=environment,
        )
        return 0

    monkeypatch.setattr(upstream_pax_launcher, "run_pax", fake_run_pax)

    with pytest.raises(AssertionError, match="os\\.execvpe returned"):
        pax_launcher.run_pax(argparse.Namespace(non_interactive=True))

    assert calls == [["python", "-m", "satyrn_agent.pax_entrypoint", "--minimal"]]
    assert upstream_pax_launcher.subprocess is original


def test_pax_launcher_refuses_prompt_sequences_an_old_ds4py_ignores(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A launcher without sequence support would silently drop every prompt but the first."""
    from ds4py.errors import Ds4pyError

    from satyrn_agent import pax_launcher

    monkeypatch.delattr(upstream_pax_launcher, "_prompt_sequence", raising=False)

    def unexpected_run_pax(
        received_args: argparse.Namespace,
        *,
        extension: AgentExtension | None = None,
        argv: Sequence[str] = (),
    ) -> int:
        raise AssertionError("ds4-py's launcher ran a sequence it cannot run")

    def unexpected_exec(file: str, argv: list[str], env: dict[str, str]) -> None:
        raise AssertionError("the parent process was replaced instead of refusing the sequence")

    monkeypatch.setattr(upstream_pax_launcher, "run_pax", unexpected_run_pax)
    monkeypatch.setattr(pax_launcher.os, "execvpe", unexpected_exec)
    original = upstream_pax_launcher.subprocess
    sequence = tmp_path / "prompts.json"
    sequence.write_text('["first", "second"]\n')

    with pytest.raises(Ds4pyError, match="prompt-sequence-file"):
        pax_launcher.run_pax(argparse.Namespace(non_interactive=True, prompt_sequence_file=sequence))

    assert upstream_pax_launcher.subprocess is original


def test_pax_launcher_refuses_a_sequence_launcher_that_still_spawns_children(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A ds4-py without in-process sequence support would break the sandboxed /proc/self grant."""
    from ds4py.errors import Ds4pyError

    from satyrn_agent import pax_launcher

    monkeypatch.delattr(upstream_pax_launcher, "_run_pax_sequence", raising=False)
    sequence = argparse.Namespace(non_interactive=True, prompt_sequence_file=argparse.Namespace())

    with pytest.raises(Ds4pyError, match="in-process PAX prompt-sequence support"):
        pax_launcher.run_pax(sequence)


def test_pax_launcher_delegates_prompt_sequences_without_replacing_the_process(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A sequence runs inside this process so the sandbox keeps its /proc/self grant."""
    from satyrn_agent import pax_launcher

    calls: list[argparse.Namespace] = []
    original = SimpleNamespace(Popen=Mock(), TimeoutExpired=subprocess.TimeoutExpired)
    monkeypatch.setattr(upstream_pax_launcher, "subprocess", original)
    monkeypatch.setattr(upstream_pax_launcher, "_prompt_sequence", lambda args: ("first", "second"), raising=False)
    monkeypatch.setattr(upstream_pax_launcher, "_run_pax_sequence", lambda sequence, env: 0, raising=False)

    def unexpected_exec(file: str, argv: list[str], env: dict[str, str]) -> None:
        raise AssertionError("a prompt sequence must not replace the parent process")

    monkeypatch.setattr(pax_launcher.os, "execvpe", unexpected_exec)

    def fake_run_pax(
        received_args: argparse.Namespace,
        *,
        extension: AgentExtension | None = None,
        argv: Sequence[str] = (),
    ) -> int:
        del extension, argv
        calls.append(received_args)
        return 17

    monkeypatch.setattr(upstream_pax_launcher, "run_pax", fake_run_pax)
    sequence = tmp_path / "prompts.json"
    sequence.write_text('["first", "second"]\n')
    args = argparse.Namespace(non_interactive=True, prompt_sequence_file=sequence)

    assert pax_launcher.run_pax(args) == 17

    assert calls == [args]
    assert upstream_pax_launcher.subprocess is original


def test_pax_launcher_execs_a_single_headless_prompt_when_sequences_are_supported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Requiring ds4-py's sequence support must not change the single-prompt exec."""
    from satyrn_agent import pax_launcher

    execs: list[list[str]] = []
    environment = {"DS4_PAX_HOME": "/tmp/pax-home"}

    def fake_execvpe(file: str, argv: list[str], env: dict[str, str]) -> None:
        del file, env
        execs.append(argv)
        raise RuntimeError("exec seen")

    monkeypatch.setattr(pax_launcher.os, "execvpe", fake_execvpe)
    original = SimpleNamespace(Popen=Mock(), TimeoutExpired=subprocess.TimeoutExpired)
    monkeypatch.setattr(upstream_pax_launcher, "subprocess", original)
    monkeypatch.setattr(upstream_pax_launcher, "_prompt_sequence", lambda args: None, raising=False)

    def fake_run_pax(
        received_args: argparse.Namespace,
        *,
        extension: AgentExtension | None = None,
        argv: Sequence[str] = (),
    ) -> int:
        del received_args, extension, argv
        upstream_pax_launcher.subprocess.Popen(
            ["python", "-m", "ds4py.pax_entrypoint", "--minimal"],
            env=environment,
        )
        raise AssertionError("Popen returned instead of exec")

    monkeypatch.setattr(upstream_pax_launcher, "run_pax", fake_run_pax)

    with pytest.raises(RuntimeError, match="exec seen"):
        pax_launcher.run_pax(argparse.Namespace(non_interactive=True, prompt_sequence_file=None))

    assert execs == [["python", "-m", "satyrn_agent.pax_entrypoint", "--minimal"]]
    assert upstream_pax_launcher.subprocess is original


def test_pax_launcher_appends_acp_only_when_requested(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ACP mode adds the Pax subcommand to the child command."""
    from satyrn_agent import pax_launcher
    from satyrn_agent.cli import SatyrnAgentExtension

    calls: list[list[str]] = []
    process = object()
    environment = {"DS4_PAX_HOME": "/tmp/pax-home"}

    def fake_popen(command: list[str], *, env: dict[str, str]) -> object:
        calls.append(command)
        return process

    original = SimpleNamespace(Popen=fake_popen, TimeoutExpired=subprocess.TimeoutExpired)
    monkeypatch.setattr(upstream_pax_launcher, "subprocess", original)
    extension = SatyrnAgentExtension()

    def fake_run_pax(
        received_args: argparse.Namespace,
        *,
        extension: AgentExtension | None = None,
        argv: Sequence[str] = (),
    ) -> int:
        upstream_pax_launcher.subprocess.Popen(["python", "-m", "ds4py.pax_entrypoint", "--minimal"], env=environment)
        return 0

    monkeypatch.setattr(upstream_pax_launcher, "run_pax", fake_run_pax)

    assert pax_launcher.run_pax(argparse.Namespace(), extension=extension, argv=(), acp=True) == 0
    assert calls == [["python", "-m", "satyrn_agent.pax_entrypoint", "acp"]]


def test_acp_cli_routes_through_pax_launcher(monkeypatch: pytest.MonkeyPatch) -> None:
    """The acp subcommand strips its own token and launches Pax in ACP mode."""
    from satyrn_agent import pax_launcher
    from satyrn_agent.cli import SatyrnAgentExtension, main

    calls: list[tuple[argparse.Namespace, tuple[str, ...], bool]] = []

    def fake_run_pax(
        args: argparse.Namespace,
        *,
        extension: AgentExtension | None = None,
        argv: Sequence[str] = (),
        acp: bool = False,
    ) -> int:
        calls.append((args, tuple(argv), acp))
        return 0

    monkeypatch.setattr(pax_launcher, "run_pax", fake_run_pax)
    extension = SatyrnAgentExtension()

    assert main(["acp", "--model", "bonsai.gguf", "--ctx", "20480"], extension=extension) == 0
    args, argv, acp = calls[0]
    assert acp is True
    assert args.ui == "pax"
    assert args.model == "bonsai.gguf"
    assert args.ctx == 20480
    assert argv == ("--model", "bonsai.gguf", "--ctx", "20480")


def test_pax_launcher_restores_subprocess_after_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed child launch must not affect later users of ds4-py's launcher."""
    from satyrn_agent import pax_launcher

    original = upstream_pax_launcher.subprocess

    def fail_run_pax(
        args: argparse.Namespace,
        *,
        extension: AgentExtension | None = None,
        argv: Sequence[str] = (),
    ) -> int:
        raise RuntimeError("launch failed")

    monkeypatch.setattr(upstream_pax_launcher, "run_pax", fail_run_pax)

    with pytest.raises(RuntimeError, match="launch failed"):
        pax_launcher.run_pax(argparse.Namespace())

    assert upstream_pax_launcher.subprocess is original


@pytest.mark.parametrize("explicit_extension", [True, False])
def test_pax_cli_routes_through_satyrn_launcher(
    monkeypatch: pytest.MonkeyPatch,
    explicit_extension: bool,
) -> None:
    """The parent CLI must select the child entrypoint that owns the Satyrn banner."""
    from satyrn_agent import pax_launcher
    from satyrn_agent.cli import SatyrnAgentExtension, main

    calls: list[tuple[argparse.Namespace, AgentExtension | None, tuple[str, ...]]] = []

    def fake_run_pax(
        args: argparse.Namespace,
        *,
        extension: AgentExtension | None = None,
        argv: Sequence[str] = (),
    ) -> int:
        calls.append((args, extension, tuple(argv)))
        return 0

    monkeypatch.setattr(pax_launcher, "run_pax", fake_run_pax)
    extension = SatyrnAgentExtension() if explicit_extension else None

    assert main(["--ui", "pax"], extension=extension) == 0
    assert len(calls) == 1
    args, received_extension, argv = calls[0]
    assert args.ui == "pax"
    if explicit_extension:
        assert received_extension is extension
    else:
        assert isinstance(received_extension, SatyrnAgentExtension)
    assert argv == ("--ui", "pax")


def test_stock_cli_supplies_default_satyrn_extension(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Copying the driver must not replace Satyrn's default stock engine with ds4-py's."""
    from ds4py import agent_cli

    from satyrn_agent.cli import SatyrnAgentExtension, main

    monkeypatch.chdir(tmp_path)
    calls: list[tuple[AgentExtension | None, object]] = []

    def fake_command(
        args: argparse.Namespace,
        *,
        extension: AgentExtension | None = None,
        extension_config: object = None,
        project_dir: Path | None = None,
    ) -> int:
        calls.append((extension, extension_config))
        return 0

    monkeypatch.setattr(agent_cli, "command", fake_command)

    assert main([]) == 0
    assert len(calls) == 1
    extension, _ = calls[0]
    assert isinstance(extension, SatyrnAgentExtension)


def test_noninteractive_cli_still_requires_a_prompt(capsys: pytest.CaptureFixture[str]) -> None:
    """The Satyrn driver adaptation must retain ds4-py's parser validation."""
    from satyrn_agent.cli import SatyrnAgentExtension, main

    with pytest.raises(SystemExit) as error:
        main(["--non-interactive"], extension=SatyrnAgentExtension())

    assert error.value.code == 2
    assert "--non-interactive requires --prompt, --prompt-file, or --prompt-sequence-file" in capsys.readouterr().err


def test_pax_cli_preserves_missing_pax_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Satyrn's launcher routing must retain ds4-py's optional-dependency diagnostic."""
    from satyrn_agent import cli

    monkeypatch.setattr(cli, "find_spec", lambda name: None)

    assert cli.main(["--ui", "pax"], extension=cli.SatyrnAgentExtension()) == 1
    assert capsys.readouterr().err == ("satyrn-agent: pydantic-ai-pax not found; install ds4py with the agent extra\n")


def test_pax_cli_accepts_a_prompt_sequence(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The local Pax launcher supports prompt sequences in one conversation."""
    from satyrn_agent import cli

    sequence_file = tmp_path / "prompts.json"
    sequence_file.write_text('["first"]\n')
    calls: list[tuple[argparse.Namespace, tuple[str, ...], bool]] = []

    def fake_pax(
        args: argparse.Namespace,
        *,
        extension: object = None,
        argv: Sequence[str] = (),
        acp: bool = False,
    ) -> int:
        calls.append((args, tuple(argv), acp))
        return 0

    monkeypatch.setattr(cli, "_run_pax", fake_pax)

    assert (
        cli.main(
            ["--ui", "pax", "--non-interactive", "--prompt-sequence-file", str(sequence_file)],
            extension=cli.SatyrnAgentExtension(),
        )
        == 0
    )
    assert len(calls) == 1
    args, _, acp = calls[0]
    assert args.prompt_sequence_file == sequence_file
    assert acp is False


def test_prompt_sequence_requires_non_interactive(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Satyrn's driver refuses a sequence without --non-interactive."""
    from satyrn_agent import cli

    sequence_file = tmp_path / "prompts.json"
    sequence_file.write_text('["first"]\n')

    with pytest.raises(SystemExit) as error:
        cli.main(["--prompt-sequence-file", str(sequence_file)], extension=cli.SatyrnAgentExtension())

    assert error.value.code == 2
    assert "--prompt-sequence-file requires --non-interactive" in capsys.readouterr().err


def test_prompt_sequence_main_passes_prefix_and_trace_to_command(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The stock route delegates sequences with --prefix-file and --trace to ds4-py."""
    from satyrn_agent import cli

    sequence_file = tmp_path / "prompts.json"
    sequence_file.write_text('["first", "second"]\n')
    prefix_file = tmp_path / "prefix.md"
    prefix_file.write_text("USER: earlier\nASSISTANT: answer\n")
    trace_file = tmp_path / "trace.jsonl"
    calls: list[tuple[argparse.Namespace, object, object, Path | None]] = []

    def fake_command(
        args: argparse.Namespace,
        *,
        extension: object = None,
        extension_config: object = None,
        project_dir: Path | None = None,
    ) -> int:
        calls.append((args, extension, extension_config, project_dir))
        return 0

    monkeypatch.setattr(cli.agent_cli, "command", fake_command)
    monkeypatch.setattr(
        cli.SatyrnAgentExtension,
        "resolve_extension_config",
        lambda self, args, project_dir: "settings",
    )
    extension = cli.SatyrnAgentExtension()

    code = cli.main(
        [
            "--non-interactive",
            "--read-only",
            "--prompt-sequence-file",
            str(sequence_file),
            "--prefix-file",
            str(prefix_file),
            "--trace",
            str(trace_file),
        ],
        extension=extension,
    )

    assert code == 0
    assert len(calls) == 1
    args, received_extension, extension_config, project_dir = calls[0]
    assert (received_extension, extension_config, project_dir) == (extension, "settings", Path.cwd())
    assert args.prompt_sequence_file == sequence_file
    assert args.prefix_file == prefix_file
    assert args.trace == trace_file
