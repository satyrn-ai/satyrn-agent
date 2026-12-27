"""Satyrn startup artwork rendering contracts."""

from __future__ import annotations

import argparse
import asyncio
import importlib
import re
import runpy
import subprocess
from collections.abc import Sequence
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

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


def test_pax_cli_rejects_a_prompt_sequence(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """The PAX route must reject a prompt sequence instead of silently dropping it."""
    from satyrn_agent import cli

    sequence_file = tmp_path / "prompts.json"
    sequence_file.write_text('["first"]\n')
    reached: list[int] = []

    def fake_pax(*args: object, **kwargs: object) -> int:
        reached.append(1)
        return 99

    monkeypatch.setattr(cli, "_run_pax", fake_pax)

    with pytest.raises(SystemExit) as error:
        cli.main(
            ["--ui", "pax", "--non-interactive", "--prompt-sequence-file", str(sequence_file)],
            extension=cli.SatyrnAgentExtension(),
        )

    assert error.value.code == 2
    assert reached == []
    assert "--prompt-sequence-file is not supported with --ui pax" in capsys.readouterr().err


def test_prompt_sequence_file_routes_to_sequence_runner(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from satyrn_agent import cli
    from satyrn_agent.cli import main

    sequence_file = tmp_path / "prompts.json"
    sequence_file.write_text('["first", "second"]\n')
    calls: list[Path] = []

    def fake_sequence(
        args: argparse.Namespace,
        *,
        extension: object,
        project_dir: Path,
    ) -> int:
        calls.append(args.prompt_sequence_file)
        return 7

    monkeypatch.setattr(cli, "_run_stock_sequence", fake_sequence)

    assert main(["--non-interactive", "--prompt-sequence-file", str(sequence_file)]) == 7
    assert calls == [sequence_file]


def test_read_prompt_sequence_validates_shape(tmp_path: Path) -> None:
    from ds4py.errors import Ds4pyError

    from satyrn_agent import cli

    path = tmp_path / "prompts.json"
    path.write_text('["first", "second"]\n')
    assert cli._read_prompt_sequence(path) == ("first", "second")

    for content, message in (
        ("[]", "must be a non-empty JSON list of non-empty strings"),
        ("{}", "must be a non-empty JSON list of non-empty strings"),
        ('["ok", ""]', "item 2 must be a non-empty string"),
        ('["ok", 3]', "item 2 must be a non-empty string"),
        ("not json", "Cannot read prompt sequence"),
    ):
        path.write_text(content)
        with pytest.raises(Ds4pyError, match=re.escape(f"{path}")) as error:
            cli._read_prompt_sequence(path)
        assert message in str(error.value)


def test_prompt_sequence_runs_prompts_in_order_and_stops_on_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from typing import cast

    from ds4py.runtime import AgentRuntime

    from satyrn_agent import cli

    seen: list[str] = []

    async def fake_run(runtime: object, prompt: str, *, program: str) -> int:
        assert program == "satyrn-agent"
        seen.append(prompt)
        return 1 if prompt == "second" else 0

    monkeypatch.setattr("ds4py.noninteractive.run_noninteractive", fake_run)

    runtime = cast("AgentRuntime", object())
    code = asyncio.run(cli._run_prompt_sequence(runtime, ("first", "second", "third"), program="satyrn-agent"))
    assert code == 1
    assert seen == ["first", "second"]
    assert capsys.readouterr().err == "satyrn-agent: prompt 2 of 3 failed\n"


def test_read_prompt_sequence_rejects_a_nul_before_any_runtime_opens(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """The engine takes a C string, so a NUL would cut the prompt short."""
    from satyrn_agent import cli

    sequence_file = tmp_path / "prompts.json"
    sequence_file.write_text('["first", "edit\\u0000only docs"]\n')
    opened: list[int] = []

    def fake_open_runtime(*args: object, **kwargs: object) -> object:
        opened.append(1)
        raise AssertionError("no runtime may open for a rejected sequence")

    monkeypatch.setattr(cli.agent_cli, "open_runtime", fake_open_runtime)
    monkeypatch.setattr(
        cli.SatyrnAgentExtension,
        "resolve_extension_config",
        lambda self, args, project_dir: "settings",
    )

    code = cli.main(
        ["--non-interactive", "--prompt-sequence-file", str(sequence_file)],
        extension=cli.SatyrnAgentExtension(),
    )

    assert code == 1
    assert opened == []
    assert capsys.readouterr().err == (
        f"satyrn-agent: Prompt sequence {sequence_file} item 2 must not contain a NUL character\n"
    )


def _sequence_args(path: Path) -> argparse.Namespace:
    return argparse.Namespace(prompt_sequence_file=path, read_only=False)


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ([], "--prompt-sequence-file requires --non-interactive"),
        (["--prompt", "hello"], "cannot be combined with --prompt or --prompt-file"),
        (["--prompt-file", "prompt.md"], "cannot be combined with --prompt or --prompt-file"),
        (["--prefix-file", "prefix.md"], "cannot be combined with --prefix-file or --trace"),
        (["--trace", "trace.jsonl"], "cannot be combined with --prefix-file or --trace"),
    ],
)
def test_prompt_sequence_rejects_an_unsupported_option(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    extra: list[str],
    message: str,
) -> None:
    """The stock parser refuses every combination the sequence route cannot honour."""
    from satyrn_agent import cli

    sequence_file = tmp_path / "prompts.json"
    sequence_file.write_text('["first"]\n')
    argv = ["--prompt-sequence-file", str(sequence_file), *extra]
    if "--non-interactive" not in extra and message != "--prompt-sequence-file requires --non-interactive":
        argv.insert(0, "--non-interactive")

    with pytest.raises(SystemExit) as error:
        cli.main(argv, extension=cli.SatyrnAgentExtension())

    assert error.value.code == 2
    assert message in capsys.readouterr().err


def test_stock_sequence_runs_the_sequence_in_one_runtime(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from collections.abc import Generator
    from contextlib import contextmanager

    from satyrn_agent import cli

    sequence_file = tmp_path / "prompts.json"
    sequence_file.write_text('["first", "second"]\n')
    runtime = object()
    opened: list[tuple[object, ...]] = []
    seen: list[str] = []

    @contextmanager
    def fake_open_runtime(
        args: argparse.Namespace,
        project_dir: Path,
        *,
        read_only: bool,
        extension: object,
        extension_config: object,
    ) -> Generator[object]:
        opened.append((args, project_dir, read_only, extension, extension_config))
        yield runtime

    async def fake_run(active_runtime: object, prompt: str, *, program: str) -> int:
        assert active_runtime is runtime
        assert program == "satyrn-agent"
        seen.append(prompt)
        return 0

    monkeypatch.setattr(cli.agent_cli, "open_runtime", fake_open_runtime)
    monkeypatch.setattr("ds4py.noninteractive.run_noninteractive", fake_run)
    monkeypatch.setattr(
        cli.SatyrnAgentExtension,
        "resolve_extension_config",
        lambda self, args, project_dir: "settings",
    )
    extension = cli.SatyrnAgentExtension()
    args = _sequence_args(sequence_file)

    code = cli._run_stock_sequence(args, extension=extension, project_dir=tmp_path)

    assert code == 0
    assert seen == ["first", "second"]
    assert opened == [(args, tmp_path, False, extension, "settings")]
