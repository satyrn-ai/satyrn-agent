from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any, Literal, cast

import pytest
from ds4py import ThinkMode
from ds4py.agent_composition import EngineOpenOptions
from ds4py.engine.decode import PlainStep
from ds4py.engine.decode import SpeculativeStep as Ds4SpeculativeStep
from ds4py.engine.lifecycle import SessionEvent
from pydantic_ai.messages import (
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    PartStartEvent,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
)

from satyrn_agent.cli import SatyrnAgentExtension, main, resolve_config
from satyrn_agent.config import (
    DFlashMode,
    MTPMode,
    ReasoningEffort,
    SatyrnConfig,
    ThinkCloseMode,
)
from satyrn_agent.errors import ConfigurationError
from tests.e2e.model_free._harness import (
    native_for,
    native_for_rounds,
    native_for_thinking_tool_exchange,
    open_harness,
    scripted_tool_exchange,
)
from tests.e2e.model_free._native import ScenarioFakeNative


def options(
    *,
    temperature: float | None = None,
    top_k: int | None = None,
    top_p: float | None = None,
    min_p: float | None = None,
) -> EngineOpenOptions:
    return EngineOpenOptions(
        model="scenario.gguf",
        ctx=100_000,
        backend="metal",
        think=3,
        seed=1,
        threads=0,
        lib=None,
        tokens=50,
        interactive=False,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        min_p=min_p,
    )


def parse(extension: SatyrnAgentExtension, argv: list[str]) -> argparse.Namespace:
    from ds4py import agent_cli

    return agent_cli.parser(extension).parse_args(argv)


def resolved(
    project_dir: Path,
    argv: list[str],
    *,
    toml: str | None = None,
    generic: list[str] | None = None,
) -> SatyrnConfig:
    if toml is not None:
        (project_dir / "pyproject.toml").write_text(toml)
    extension = SatyrnAgentExtension()
    args = parse(extension, [*argv, *(generic or [])])
    document = extension.resolve_extension_config(args, project_dir)
    generic_args = parse(extension, generic or [])
    typed = options(
        temperature=generic_args.temp,
        top_k=generic_args.top_k,
        top_p=generic_args.top_p,
        min_p=generic_args.min_p,
    )
    return resolve_config(typed, document)


def test_absent_project_file_uses_domain_defaults(tmp_path: Path) -> None:
    config = resolved(tmp_path, [])

    assert config.dflash is DFlashMode.AUTO
    assert config.drafter_path is None
    assert config.draft_tokens == 0
    assert config.think_budget is None
    assert config.mtp is MTPMode.AUTO
    assert config.builtin_mtp_draft_tokens == 0
    assert config.mtp_p_min is None
    assert config.reasoning_effort is None


def test_only_current_directory_is_read(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text('[tool.satyrn]\ndflash = "off"\ndraft_tokens = 9\n')
    child = tmp_path / "child"
    child.mkdir()
    (child / "pyproject.toml").write_text("[project]\nname = 'child'\n")

    config = resolved(child, [])

    assert config.dflash is DFlashMode.AUTO
    assert config.draft_tokens == 0


def test_project_cli_precedence_paths_and_explicit_zero_sampling(tmp_path: Path) -> None:
    toml = """
[tool.satyrn]
dflash = "off"
drafter_path = "models/project.gguf"
draft_tokens = 7
think_budget = { max_tokens = 512, bias = 3.0 }

[tool.satyrn.sampling]
temperature = 0.8
top_k = 40
top_p = 0.9
min_p = 0.2
"""
    config = resolved(
        tmp_path,
        [
            "--dflash",
            "auto",
            "--drafter",
            "~/cli.gguf",
            "--draft-tokens",
            "0",
            "--think-budget",
            "256",
        ],
        toml=toml,
        generic=["--temp", "0", "--top-k", "0", "--top-p", "0", "--min-p", "0"],
    )

    assert config.dflash is DFlashMode.AUTO
    assert config.drafter_path == Path.home() / "cli.gguf"
    assert config.draft_tokens == 0
    assert config.think_budget is not None
    assert (config.think_budget.max_tokens, config.think_budget.bias) == (256, 3.0)
    assert config.sampling.temperature == 0.0
    assert config.sampling.top_k == 0
    assert config.sampling.top_p == 0.0
    assert config.sampling.min_p == 0.0


def test_project_relative_drafter_uses_toml_directory(tmp_path: Path) -> None:
    config = resolved(
        tmp_path,
        [],
        toml='[tool.satyrn]\ndrafter_path = "models/drafter.gguf"\n',
    )

    assert config.drafter_path == tmp_path / "models/drafter.gguf"


@pytest.mark.parametrize(
    ("toml", "argv", "expected"),
    [
        (
            '[tool.satyrn]\nthink_budget = { max_tokens = 50, bias = 4.0, close = "force", until_first_write = true }\n',
            [],
            (50, 4.0, ThinkCloseMode.FORCE, True),
        ),
        (
            None,
            ["--think-budget", "12", "--think-close", "force"],
            (12, 2.0, ThinkCloseMode.FORCE, False),
        ),
        (
            None,
            ["--think-budget", "12", "--think-until-first-write"],
            (12, 2.0, ThinkCloseMode.BIAS, True),
        ),
        (
            '[tool.satyrn]\nthink_budget = { max_tokens = 50, bias = 4.0, close = "force", until_first_write = true }\n',
            ["--think-budget", "12", "--think-close", "bias", "--no-think-until-first-write"],
            (12, 4.0, ThinkCloseMode.BIAS, False),
        ),
    ],
)
def test_think_close_and_first_write_source_rules(
    tmp_path: Path,
    toml: str | None,
    argv: list[str],
    expected: tuple[int, float, ThinkCloseMode, bool],
) -> None:
    config = resolved(tmp_path, argv, toml=toml)

    assert config.think_budget is not None
    assert (
        config.think_budget.max_tokens,
        config.think_budget.bias,
        config.think_budget.close,
        config.think_budget.until_first_write,
    ) == expected


def test_no_think_budget_clears_all_project_think_fields(tmp_path: Path) -> None:
    config = resolved(
        tmp_path,
        ["--no-think-budget"],
        toml=(
            '[tool.satyrn]\nthink_budget = { max_tokens = 50, bias = 4.0, close = "force", until_first_write = true }\n'
        ),
    )

    assert config.think_budget is None


@pytest.mark.parametrize(
    ("toml", "argv", "expected"),
    [
        (None, ["--think-budget", "12"], (12, 2.0)),
        (
            "[tool.satyrn]\nthink_budget = { max_tokens = 50, bias = 4.0 }\n",
            ["--think-bias", "1.5"],
            (50, 1.5),
        ),
        (None, ["--think-budget", "12", "--think-bias", "3.5"], (12, 3.5)),
        ("[tool.satyrn]\nthink_budget = { max_tokens = 50, bias = 4.0 }\n", [], (50, 4.0)),
        (
            "[tool.satyrn]\nthink_budget = { max_tokens = 50, bias = 4.0 }\n",
            ["--no-think-budget"],
            None,
        ),
    ],
)
def test_think_budget_source_rules(
    tmp_path: Path,
    toml: str | None,
    argv: list[str],
    expected: tuple[int, float] | None,
) -> None:
    config = resolved(tmp_path, argv, toml=toml)
    actual = None if config.think_budget is None else (config.think_budget.max_tokens, config.think_budget.bias)
    assert actual == expected


@pytest.mark.parametrize(
    ("toml", "argv", "match"),
    [
        (None, ["--think-bias", "2"], "effective think budget"),
        (None, ["--think-close", "force"], "effective think budget"),
        (None, ["--think-until-first-write"], "effective think budget"),
        (None, ["--no-think-budget", "--think-close", "force"], "conflicts"),
        (None, ["--no-think-budget", "--think-until-first-write"], "conflicts"),
        (None, ["--no-think-budget", "--think-budget", "2"], "conflicts"),
        (
            "[tool.satyrn]\nthink_budget = { max_tokens = 50, bias = 4.0 }\n",
            ["--no-think-budget", "--think-bias", "2"],
            "conflicts",
        ),
        ("[tool.satyrn]\nunknown = 1\n", [], "unknown config fields"),
        ("[tool.satyrn]\ndraft_tokens = true\n", [], "must be an integer"),
        ("[tool.satyrn]\ndraft_tokens = -1\n", [], "at least 0"),
        ('[tool.satyrn]\ndflash = "on"\n', [], "drafter_path is required"),
        ("[tool.satyrn.sampling]\ntop_k = -1\n", [], "at least 0"),
        ("[tool.satyrn.sampling]\ntop_p = 2.0\n", [], "between 0 and 1"),
        ("[tool.satyrn]\nthink_budget = { max_tokens = 50 }\n", [], "requires max_tokens and bias"),
        ("tool = 1\n", [], "tool must be a table"),
        ("[tool]\nsatyrn = 1\n", [], "tool.satyrn must be a table"),
        ("[tool.satyrn]\ndrafter_path = 1\n", [], "drafter_path must be a string"),
        ("[tool.satyrn]\nthink_budget = 1\n", [], "think_budget must be an object"),
        ("[tool.satyrn]\nsampling = 1\n", [], "sampling must be an object"),
    ],
)
def test_invalid_settings_fail_before_native_open(
    tmp_path: Path,
    toml: str | None,
    argv: list[str],
    match: str,
) -> None:
    with pytest.raises((ConfigurationError, TypeError, ValueError), match=match):
        resolved(tmp_path, argv, toml=toml)


@pytest.mark.parametrize("argv", [["--think-budget", "0"], ["--draft-tokens", "-1"]])
def test_non_positive_cli_numbers_are_argparse_errors(tmp_path: Path, argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        resolved(tmp_path, argv)


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_non_finite_cli_think_bias_is_rejected(tmp_path: Path, value: str) -> None:
    with pytest.raises(ConfigurationError, match="finite") as caught:
        resolved(tmp_path, ["--think-budget", "2", f"--think-bias={value}"])

    assert "pyproject.toml" not in str(caught.value)


@pytest.mark.parametrize("toml", [None, "[project]\nname = 'unrelated'\n"])
def test_cli_dflash_on_without_drafter_does_not_name_project_file(tmp_path: Path, toml: str | None) -> None:
    with pytest.raises(ConfigurationError, match="drafter_path is required") as caught:
        resolved(tmp_path, ["--dflash", "on"], toml=toml)

    assert "pyproject.toml" not in str(caught.value)


@pytest.mark.parametrize("blank", ["", "   "])
def test_project_empty_drafter_does_not_become_project_directory(tmp_path: Path, blank: str) -> None:
    with pytest.raises(ConfigurationError, match="non-empty") as caught:
        resolved(tmp_path, [], toml=f'[tool.satyrn]\ndflash = "on"\ndrafter_path = "{blank}"\n')

    assert str(caught.value).startswith(f"{tmp_path}/pyproject.toml: ")


@pytest.mark.parametrize("blank", ["", "   "])
def test_cli_empty_drafter_does_not_become_project_directory(tmp_path: Path, blank: str) -> None:
    with pytest.raises(ConfigurationError, match="non-empty") as caught:
        resolved(tmp_path, ["--dflash", "on", "--drafter", blank])

    assert "pyproject.toml" not in str(caught.value)


@pytest.mark.parametrize("blank", ["", "   "])
def test_project_auto_empty_drafter_is_rejected_with_source(tmp_path: Path, blank: str) -> None:
    with pytest.raises(ConfigurationError, match="drafter_path must be non-empty") as caught:
        resolved(tmp_path, [], toml=f'[tool.satyrn]\ndrafter_path = "{blank}"\n')

    assert str(caught.value).startswith(f"{tmp_path}/pyproject.toml: ")


@pytest.mark.parametrize("blank", ["", "   "])
@pytest.mark.parametrize("project_dflash", [None, "on"])
def test_cli_empty_drafter_over_project_drafter_is_unsourced(
    tmp_path: Path,
    project_dflash: str | None,
    blank: str,
) -> None:
    mode = "" if project_dflash is None else f'dflash = "{project_dflash}"\n'
    with pytest.raises(ConfigurationError, match="non-empty") as caught:
        resolved(
            tmp_path,
            ["--drafter", blank],
            toml=f'[tool.satyrn]\n{mode}drafter_path = "models/drafter.gguf"\n',
        )

    assert "pyproject.toml" not in str(caught.value)


@pytest.mark.parametrize("blank", ["", "   "])
def test_cli_auto_empty_drafter_is_rejected_without_source(tmp_path: Path, blank: str) -> None:
    with pytest.raises(ConfigurationError, match="drafter_path must be non-empty") as caught:
        resolved(tmp_path, ["--drafter", blank])

    assert "pyproject.toml" not in str(caught.value)


def test_project_dflash_on_without_drafter_names_project_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="drafter_path is required") as caught:
        resolved(tmp_path, [], toml='[tool.satyrn]\ndflash = "on"\n')

    assert str(caught.value).startswith(f"{tmp_path}/pyproject.toml: ")


def test_project_and_cli_dflash_on_without_drafter_names_project_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="drafter_path is required") as caught:
        resolved(
            tmp_path,
            ["--dflash", "on"],
            toml='[tool.satyrn]\ndflash = "on"\n',
        )

    assert str(caught.value).startswith(f"{tmp_path}/pyproject.toml: ")


def test_cli_dflash_on_uses_project_drafter(tmp_path: Path) -> None:
    config = resolved(
        tmp_path,
        ["--dflash", "on"],
        toml='[tool.satyrn]\ndrafter_path = "models/drafter.gguf"\n',
    )

    assert config.dflash is DFlashMode.ON
    assert config.drafter_path == tmp_path / "models/drafter.gguf"


def test_cli_budget_inheriting_invalid_project_bias_names_project_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="bias must be finite") as caught:
        resolved(
            tmp_path,
            ["--think-budget", "5"],
            toml="[tool.satyrn]\nthink_budget = { max_tokens = 50, bias = nan }\n",
        )

    assert str(caught.value).startswith(f"{tmp_path}/pyproject.toml: ")


def test_generic_sampling_cli_override_repairs_invalid_project_value(tmp_path: Path) -> None:
    config = resolved(
        tmp_path,
        [],
        toml="[tool.satyrn.sampling]\ntop_p = 2.0\n",
        generic=["--top-p", "0.9"],
    )

    assert config.sampling.top_p == 0.9


def test_invalid_project_sampling_names_project_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="top_p must be between 0 and 1") as caught:
        resolved(tmp_path, [], toml="[tool.satyrn.sampling]\ntop_p = 2.0\n")

    assert str(caught.value).startswith(f"{tmp_path}/pyproject.toml: ")


def test_cli_think_bias_without_budget_checks_budget_before_bias_value(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="effective think budget"):
        resolved(tmp_path, ["--think-bias=nan"])


def test_non_finite_generic_sampling_cli_does_not_name_project_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="temperature must be finite") as caught:
        resolved(
            tmp_path,
            [],
            toml="[project]\nname = 'unrelated'\n",
            generic=["--temp=nan"],
        )

    assert "pyproject.toml" not in str(caught.value)


def test_malformed_toml_names_source_file(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"pyproject\.toml"):
        resolved(tmp_path, [], toml="[tool.satyrn\n")


def test_top_level_satyrn_error_has_program_label(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from satyrn_agent.errors import DFlashUnavailable

    extension = SatyrnAgentExtension()
    monkeypatch.setattr(
        extension,
        "resolve_extension_config",
        lambda args, project_dir: (_ for _ in ()).throw(DFlashUnavailable("missing test binding")),
    )
    monkeypatch.chdir(tmp_path)

    assert main([], extension=extension) == 1
    assert capsys.readouterr().err == "satyrn-agent: missing test binding\n"


def test_invalid_project_value_type_has_program_label_without_traceback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / "pyproject.toml").write_text("[tool.satyrn]\nthink_budget = 1\n")
    monkeypatch.chdir(tmp_path)

    assert main([]) == 1
    captured = capsys.readouterr()
    assert captured.err == f"satyrn-agent: {tmp_path}/pyproject.toml: think_budget must be an object\n"
    assert "Traceback" not in captured.err


def test_yolo_remains_invalid(tmp_path: Path) -> None:
    extension = SatyrnAgentExtension()
    with pytest.raises(SystemExit):
        parse(extension, ["--yolo"])


def test_extension_protocol_noops_are_safe_before_controller_configuration() -> None:
    extension = SatyrnAgentExtension()

    assert extension.configure_commands(cast("Any", object()), cast("Any", object())) is None
    assert extension.before_identity_change() is None
    assert extension.after_identity_change() is None


def test_resolve_config_rejects_a_non_mapping_document() -> None:
    with pytest.raises(TypeError, match="must be a mapping"):
        resolve_config(options(), object())


def test_resolve_config_rejects_non_mapping_sampling_for_direct_documents() -> None:
    with pytest.raises(TypeError, match="sampling must be an object"):
        resolve_config(options(), {"sampling": 1})


def test_resolve_config_preserves_unsourced_validation_errors() -> None:
    with pytest.raises(ConfigurationError, match="unknown config fields") as caught:
        resolve_config(options(), {"unknown": 1})

    assert caught.value.__cause__ is None


@pytest.mark.parametrize(
    ("sampling_argv", "expected"),
    [
        ([], (0.7, 20, 0.95, 0.05)),
        (["--temp", "0", "--top-k", "0", "--top-p", "0", "--min-p", "0"], (0.0, 0, 0.0, 0.0)),
    ],
)
def test_public_runtime_maps_typed_options_and_exact_sampling_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sampling_argv: list[str],
    expected: tuple[float, int, float, float],
) -> None:
    native = native_for("answer")
    lib = tmp_path / "libds4.dylib"
    argv = [
        "--model",
        "custom.gguf",
        "--ctx",
        "4096",
        "--metal",
        "--nothink",
        "--seed",
        "0",
        "--threads",
        "3",
        "--lib",
        str(lib),
        "--tokens",
        "123",
        "--dflash",
        "off",
        *sampling_argv,
    ]

    with open_harness(tmp_path, native, argv, monkeypatch) as harness:
        opened = harness.opened[0]
        assert opened["model"] == "custom.gguf"
        assert opened["ctx"] == 4096
        assert opened["backend"] == "metal"
        assert opened["think"] == 0
        assert opened["seed"] == 0
        assert opened["threads"] == 3
        assert opened["lib"] == lib
        assert opened["interactive"] is False
        assert opened["config"].dflash is DFlashMode.OFF
        policy = harness.runtime.model.sampling
        assert policy is harness.wrappers[0].sampling_defaults
        assert policy.temperature == pytest.approx(expected[0])
        assert policy.top_k == expected[1]
        assert policy.top_p == pytest.approx(expected[2])
        assert policy.min_p == pytest.approx(expected[3])
        assert policy.seed == 0
        assert harness.runtime.model.max_tokens == 123


@pytest.mark.parametrize("enabled", [False, True])
def test_embedded_mtp_is_distinct_and_forwarded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, enabled: bool) -> None:
    extension = SatyrnAgentExtension()
    args = parse(extension, ["--embedded-mtp", "--mtp", "on"])
    assert args.embedded_mtp is True
    assert args.mtp == "on"

    argv = ["--dflash", "off", *(["--embedded-mtp"] if enabled else [])]
    with open_harness(tmp_path, native_for("answer"), argv, monkeypatch) as harness:
        assert harness.opened[0]["embedded_mtp"] is enabled


def test_qwen4_mtp_on_fails_during_harness_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    native = ScenarioFakeNative({"script": [0], "calls": [], "model_family": "qwen4_35b"})
    with (
        pytest.raises(ConfigurationError, match="MTP"),
        open_harness(tmp_path, native, ["--dflash", "off", "--mtp", "on"], monkeypatch),
    ):
        pass


def test_qwen4_embedded_mtp_option_uses_native_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    native = ScenarioFakeNative({"script": [0], "calls": [], "model_family": "qwen4_35b"})
    with open_harness(tmp_path, native, ["--dflash", "off", "--embedded-mtp"], monkeypatch) as harness:
        assert isinstance(harness.wrappers[0].decode_step, Ds4SpeculativeStep)


@pytest.mark.parametrize("mode", ["auto", "off"])
def test_qwen4_tri_state_auto_off_stay_plain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    native = ScenarioFakeNative({"script": [0], "calls": [], "model_family": "qwen4_35b"})
    with open_harness(tmp_path, native, ["--dflash", "off", "--mtp", mode], monkeypatch) as harness:
        assert isinstance(harness.wrappers[0].decode_step, PlainStep)


def test_qwen4_cli_presence_survives_think_re_resolution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    native = ScenarioFakeNative({"script": [0], "calls": [], "model_family": "qwen4_35b"})
    with open_harness(
        tmp_path,
        native,
        ["--dflash", "off", "--presence-penalty", "0.25"],
        monkeypatch,
    ) as harness:
        wrapper = harness.wrappers[0]
        assert wrapper.sampling_defaults.presence_penalty == 0.25
        session = harness.runtime.model.session
        session.set_think(ThinkMode.HIGH)
        assert wrapper.sampling_defaults.presence_penalty == 0.25


def test_qwen4_cli_explicit_overrides_survive_think_re_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    native = ScenarioFakeNative({"script": [0], "calls": [], "model_family": "qwen4_35b"})
    with open_harness(
        tmp_path,
        native,
        ["--dflash", "off", "--temp", "0", "--top-k", "0", "--top-p", "0", "--min-p", "0"],
        monkeypatch,
    ) as harness:
        wrapper = harness.wrappers[0]
        session = harness.runtime.model.session
        session.set_think(ThinkMode.HIGH)
        policy = wrapper.sampling_defaults
        assert (policy.temperature, policy.top_k, policy.top_p, policy.min_p) == (0.0, 0, 0.0, 0.0)
        assert not any(call["op"] == "sampling_defaults" for call in native.call_log)


def test_bonsai2_9b_cli_thinking_and_non_thinking_profiles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    native = ScenarioFakeNative(
        {
            "script": [0],
            "calls": [],
            "model_family": "bonsai2_9b",
            "sampling_defaults": {"temperature": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.0},
        }
    )
    with open_harness(tmp_path, native, ["--dflash", "off"], monkeypatch) as harness:
        policy = harness.wrappers[0].sampling_defaults
        assert (policy.temperature, policy.top_k, policy.top_p, policy.min_p) == (1.0, 20, pytest.approx(0.95), 0.0)
        assert policy.presence_penalty == pytest.approx(1.0)

    native = ScenarioFakeNative(
        {
            "script": [0],
            "calls": [],
            "model_family": "bonsai2_9b",
            "sampling_defaults": {"temperature": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.0},
        }
    )
    with open_harness(tmp_path, native, ["--dflash", "off", "--nothink"], monkeypatch) as harness:
        policy = harness.wrappers[0].sampling_defaults
        assert (policy.temperature, policy.top_k, policy.top_p, policy.min_p) == (0.7, 20, pytest.approx(0.8), 0.0)
        assert policy.presence_penalty == pytest.approx(1.5)


def test_bonsai2_9b_cli_presence_penalty_override_wins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    native = ScenarioFakeNative(
        {
            "script": [0],
            "calls": [],
            "model_family": "bonsai2_9b",
            "sampling_defaults": {"temperature": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.0},
        }
    )
    with open_harness(
        tmp_path,
        native,
        ["--dflash", "off", "--presence-penalty", "0.0"],
        monkeypatch,
    ) as harness:
        assert harness.wrappers[0].sampling_defaults.presence_penalty == 0.0


def test_bonsai2_9b_public_think_change_applies_profile_and_keeps_presence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    native = ScenarioFakeNative(
        {
            "script": [0],
            "calls": [],
            "model_family": "bonsai2_9b",
            "sampling_defaults": {"temperature": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.0},
        }
    )
    with open_harness(
        tmp_path,
        native,
        ["--dflash", "off", "--presence-penalty", "0.25"],
        monkeypatch,
    ) as harness:
        wrapper = harness.wrappers[0]
        session = harness.runtime.model.session
        session.set_think(ThinkMode.NONE)
        policy = wrapper.sampling_defaults
        assert (policy.temperature, policy.top_k, policy.top_p, policy.min_p) == (0.7, 20, pytest.approx(0.8), 0.0)
        assert policy.presence_penalty == pytest.approx(0.25)


def test_bonsai2_9b_public_think_change_preserves_explicit_overrides_and_presence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    native = ScenarioFakeNative(
        {
            "script": [0],
            "calls": [],
            "model_family": "bonsai2_9b",
            "sampling_defaults": {"temperature": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.0},
        }
    )
    with open_harness(
        tmp_path,
        native,
        [
            "--dflash",
            "off",
            "--nothink",
            "--presence-penalty",
            "0.25",
            "--temp",
            "0",
            "--top-k",
            "0",
            "--top-p",
            "0",
            "--min-p",
            "0",
        ],
        monkeypatch,
    ) as harness:
        wrapper = harness.wrappers[0]
        session = harness.runtime.model.session
        session.set_think(ThinkMode.HIGH)
        policy = wrapper.sampling_defaults
        assert (policy.temperature, policy.top_k, policy.top_p, policy.min_p) == (0.0, 0, 0.0, 0.0)
        assert policy.presence_penalty == pytest.approx(0.25)
        assert harness.runtime.model._request_config({})[0] == policy


def test_agent_request_uses_current_policy_after_public_think_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    native = ScenarioFakeNative({"script": [0], "calls": [], "model_family": "qwen4_35b"})
    with open_harness(tmp_path, native, ["--dflash", "off"], monkeypatch) as harness:
        session = harness.runtime.model.session
        session.set_think(ThinkMode.NONE)
        current = harness.wrappers[0].sampling_defaults
        request_policy = harness.runtime.model._request_config({})[0]
        assert request_policy == current


def test_qwen4_project_sampling_survives_think_re_resolution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "pyproject.toml").write_text(
        "[tool.satyrn.sampling]\ntemperature = 0.0\ntop_k = 0\ntop_p = 0.0\nmin_p = 0.0\n"
    )
    native = ScenarioFakeNative({"script": [0], "calls": [], "model_family": "qwen4_35b"})
    with open_harness(tmp_path, native, ["--dflash", "off"], monkeypatch) as harness:
        session = harness.runtime.model.session
        session.set_think(ThinkMode.HIGH)
        policy = harness.wrappers[0].sampling_defaults
        assert (policy.temperature, policy.top_k, policy.top_p, policy.min_p) == (0.0, 0, 0.0, 0.0)


def test_open_session_closes_wrapper_when_sampling_fails() -> None:
    class FailingWrapper:
        def __init__(self) -> None:
            self.closed = False

        def configure_sampling(self, options: EngineOpenOptions) -> None:
            raise ConfigurationError("injected sampling failure")

        def session(self) -> None:
            pytest.fail("session opened after sampling failure")

        def close(self) -> None:
            self.closed = True

    wrapper = FailingWrapper()
    extension = SatyrnAgentExtension(open_engine=lambda *args, **kwargs: cast("Any", wrapper))
    with pytest.raises(ConfigurationError, match="injected"):
        extension.open_session(options(), Path.cwd(), {})
    assert wrapper.closed is True


def test_real_runtime_executes_tool_call_and_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "README.md").write_text("Satyrn harness marker")
    native = native_for(scripted_tool_exchange())

    with open_harness(tmp_path, native, ["--dflash", "off", "--nothink"], monkeypatch) as harness:
        events = []
        harness.runtime.on_event(events.append, kinds={"agent_event"})
        result = asyncio.run(harness.runtime.run("Read the README"))

    parts = [part for message in result.all_messages() for part in message.parts]
    assert any(isinstance(part, ToolCallPart) and part.tool_name == "read_file" for part in parts)
    assert any(isinstance(part, ToolReturnPart) and "Satyrn harness marker" in str(part.content) for part in parts)
    agent_events = [event.payload["event"] for event in events]
    assert any(isinstance(event, FunctionToolCallEvent) for event in agent_events)
    assert any(isinstance(event, FunctionToolResultEvent) for event in agent_events)


def _thinking_starts(events: list[SessionEvent]) -> list[ThinkingPart]:
    parts = []
    for event in events:
        inner = event.payload["event"]
        if isinstance(inner, PartStartEvent) and isinstance(inner.part, ThinkingPart):
            parts.append(inner.part)
    return parts


def _tool_result_index(events: list[SessionEvent], tool_name: str) -> int:
    for index, event in enumerate(events):
        inner = event.payload["event"]
        if isinstance(inner, FunctionToolResultEvent) and inner.part.tool_name == tool_name:
            return index
    raise AssertionError(f"missing {tool_name} result")


@pytest.mark.parametrize("tool_name", ["write_file", "edit_file"])
def test_successful_file_write_suppresses_thinking_until_the_next_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tool_name: str,
) -> None:
    if tool_name == "edit_file":
        (tmp_path / "existing.txt").write_text("old text")
        parameters = {"path": "existing.txt", "old_text": "old", "new_text": "new"}
    else:
        parameters = {"path": "created.txt", "content": "new text"}
    native = native_for_thinking_tool_exchange(tool_name, parameters)
    argv = ["--dflash", "off", "--think-budget", "4096", "--think-until-first-write"]

    with open_harness(tmp_path, native, argv, monkeypatch) as harness:
        events: list[SessionEvent] = []
        harness.runtime.on_event(events.append, kinds={"agent_event"})
        asyncio.run(harness.runtime.run("write"))

        result_index = _tool_result_index(events, tool_name)
        assert _thinking_starts(events[:result_index])
        assert not _thinking_starts(events[result_index:])
        if tool_name == "edit_file":
            assert (tmp_path / "existing.txt").read_text() == "new text"
        else:
            assert (tmp_path / "created.txt").read_text() == "new text"

        events.clear()
        asyncio.run(harness.runtime.run("think again"))
        assert _thinking_starts(events)


def test_failed_write_does_not_suppress_thinking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native = native_for_thinking_tool_exchange("write_file", {"path": ".", "content": "no"})
    argv = ["--dflash", "off", "--think-budget", "4096", "--think-until-first-write"]

    with open_harness(tmp_path, native, argv, monkeypatch) as harness:
        events: list[SessionEvent] = []
        harness.runtime.on_event(events.append, kinds={"agent_event"})
        asyncio.run(harness.runtime.run("write"))

        result_index = _tool_result_index(events, "write_file")
        result = events[result_index].payload["event"]
        assert isinstance(result, FunctionToolResultEvent)
        assert isinstance(result.part, ToolReturnPart)
        assert result.part.outcome == "retried"
        assert _thinking_starts(events[result_index:])
        assert (tmp_path / ".").is_dir()


@pytest.mark.parametrize("outcome", ["failed", "denied", "interrupted"])
def test_non_success_write_outcomes_do_not_suppress_thinking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    outcome: Literal["failed", "denied", "interrupted"],
) -> None:
    native = native_for_thinking_tool_exchange("read_file", {"path": "README.md"})
    (tmp_path / "README.md").write_text("contents")
    argv = ["--dflash", "off", "--think-budget", "4096", "--think-until-first-write"]

    with open_harness(tmp_path, native, argv, monkeypatch) as harness:
        events: list[SessionEvent] = []
        harness.runtime.on_event(events.append, kinds={"agent_event"})
        part = ToolReturnPart("write_file", "not written", tool_call_id="synthetic", outcome=outcome)

        def inject_after_reset(event: SessionEvent) -> None:
            harness.runtime.model.session.emit("agent_event", event=FunctionToolResultEvent(part=part))

        harness.runtime.on_event(inject_after_reset, kinds={"run_start"})
        asyncio.run(harness.runtime.run("read"))

        result_index = _tool_result_index(events, "read_file")
        assert _thinking_starts(events[result_index:])


@pytest.mark.parametrize("tool_name", ["write_file", "edit_file", "write", "edit"])
def test_successful_write_tool_names_suppress_thinking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool_name: str
) -> None:
    native = native_for_thinking_tool_exchange("read_file", {"path": "README.md"})
    (tmp_path / "README.md").write_text("contents")
    argv = ["--dflash", "off", "--think-budget", "4096", "--think-until-first-write"]

    with open_harness(tmp_path, native, argv, monkeypatch) as harness:
        events: list[SessionEvent] = []
        harness.runtime.on_event(events.append, kinds={"agent_event"})
        part = ToolReturnPart(tool_name, "written", tool_call_id="synthetic", outcome="success")

        def inject_after_reset(event: SessionEvent) -> None:
            harness.runtime.model.session.emit("agent_event", event=FunctionToolResultEvent(part=part))

        harness.runtime.on_event(inject_after_reset, kinds={"run_start"})
        asyncio.run(harness.runtime.run("read"))

        result_index = _tool_result_index(events, "read_file")
        assert not _thinking_starts(events[result_index:])


def test_successful_shell_result_does_not_suppress_thinking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native = native_for_thinking_tool_exchange("read_file", {"path": "README.md"})
    (tmp_path / "README.md").write_text("contents")
    argv = ["--dflash", "off", "--think-budget", "4096", "--think-until-first-write"]

    with open_harness(tmp_path, native, argv, monkeypatch) as harness:
        events: list[SessionEvent] = []
        harness.runtime.on_event(events.append, kinds={"agent_event"})
        part = ToolReturnPart("run_command", "wrote shell.txt", tool_call_id="shell", outcome="success")

        def inject_after_reset(event: SessionEvent) -> None:
            harness.runtime.model.session.emit("agent_event", event=FunctionToolResultEvent(part=part))

        harness.runtime.on_event(inject_after_reset, kinds={"run_start"})
        asyncio.run(harness.runtime.run("read"))

        result_index = _tool_result_index(events, "read_file")
        assert _thinking_starts(events[result_index:])


def test_noninteractive_main_runs_and_saves_without_status_events(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import satyrn_agent

    native = native_for("final answer")

    def open_engine(model: str | Path = "ds4flash.gguf", **kwargs: Any) -> satyrn_agent.SatyrnEngine:
        return satyrn_agent.open(model, native=native, **kwargs)

    extension = SatyrnAgentExtension(open_engine=open_engine)
    monkeypatch.setenv("DS4PY_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)

    assert (
        main(
            ["--non-interactive", "--prompt", "hello", "--dflash", "off", "--nothink"],
            extension=extension,
        )
        == 0
    )
    assert capsys.readouterr().out == "final answer\n"
    records = [
        json.loads(line)
        for path in tmp_path.glob("home/sessions/*/events.jsonl")
        for line in path.read_text().splitlines()
    ]
    assert records
    assert not any(record["kind"] == "status" for record in records)


def test_prompt_sequence_main_runs_every_prompt_in_one_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import satyrn_agent

    native = native_for_rounds("one", "two")
    opened: list[str | Path] = []

    def open_engine(model: str | Path = "ds4flash.gguf", **kwargs: Any) -> satyrn_agent.SatyrnEngine:
        opened.append(model)
        return satyrn_agent.open(model, native=native, **kwargs)

    extension = SatyrnAgentExtension(open_engine=open_engine)
    monkeypatch.setenv("DS4PY_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    sequence = tmp_path / "prompts.json"
    sequence.write_text('["first", "second"]\n')

    argv = ["--non-interactive", "--prompt-sequence-file", str(sequence), "--dflash", "off", "--nothink"]
    assert main(argv, extension=extension) == 0

    assert capsys.readouterr().out == "one\ntwo\n"
    assert len(opened) == 1
    sessions = list((tmp_path / "home" / "sessions").iterdir())
    assert len(sessions) == 1
    records = [json.loads(line) for line in (sessions[0] / "events.jsonl").read_text().splitlines()]
    assert [record["kind"] for record in records].count("run_start") == 2
    assert [record["kind"] for record in records].count("run_end") == 2

    snapshots = sorted(
        (json.loads(path.read_text()) for path in (sessions[0] / "steps").glob("*/snapshots/*.json")),
        key=lambda snapshot: snapshot["timestamp"],
    )
    contents = [
        part["content"]
        for message in snapshots[-1]["messages"]
        for part in message["parts"]
        if isinstance(part.get("content"), str)
    ]
    assert contents == ["first", "one", "second", "two"]


def test_native_dflash_unavailable_is_labeled_without_traceback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import satyrn_agent

    native = ScenarioFakeNative({"script": [0], "calls": [], "missing": {"ds4_engine_has_dflash"}})

    def open_engine(model: str | Path = "ds4flash.gguf", **kwargs: Any) -> satyrn_agent.SatyrnEngine:
        return satyrn_agent.open(model, native=native, **kwargs)

    extension = SatyrnAgentExtension(open_engine=open_engine)
    monkeypatch.chdir(tmp_path)
    argv = [
        "--non-interactive",
        "--prompt",
        "hello",
        "--dflash",
        "on",
        "--drafter",
        "drafter.gguf",
    ]

    assert main(argv, extension=extension) == 1
    captured = capsys.readouterr()
    assert "satyrn-agent: DFlash bindings are missing: ds4_engine_has_dflash" in captured.err
    assert "Traceback" not in captured.err


# --- Built-in MTP and reasoning-effort CLI controls ---------------------------


def test_mtp_project_values_and_cli_precedence(tmp_path: Path) -> None:
    toml = """
[tool.satyrn]
mtp = "on"
builtin_mtp_draft_tokens = 2
mtp_p_min = 0.2
reasoning_effort = "xhigh"
"""
    config = resolved(
        tmp_path,
        [
            "--mtp",
            "auto",
            "--builtin-mtp-draft-tokens",
            "0",
            "--mtp-p-min",
            "0",
            "--reasoning-effort",
            "medium",
        ],
        toml=toml,
    )

    assert config.mtp is MTPMode.AUTO
    assert config.builtin_mtp_draft_tokens == 0
    assert config.mtp_p_min == 0.0
    assert config.reasoning_effort is ReasoningEffort.MEDIUM


def test_mtp_project_values_are_used_without_cli_flags(tmp_path: Path) -> None:
    config = resolved(
        tmp_path,
        [],
        toml=(
            '[tool.satyrn]\nmtp = "off"\nbuiltin_mtp_draft_tokens = 4\nmtp_p_min = 0.0\nreasoning_effort = "medium"\n'
        ),
    )

    assert config.mtp is MTPMode.OFF
    assert config.builtin_mtp_draft_tokens == 4
    assert config.mtp_p_min == 0.0
    assert config.reasoning_effort is ReasoningEffort.MEDIUM


@pytest.mark.parametrize(
    ("toml", "argv", "match"),
    [
        ('[tool.satyrn]\nmtp = "bogus"\n', [], "mtp must be auto, on, or off"),
        ("[tool.satyrn]\nbuiltin_mtp_draft_tokens = true\n", [], "must be an integer"),
        ("[tool.satyrn]\nbuiltin_mtp_draft_tokens = -1\n", [], "at least 0"),
        ("[tool.satyrn]\nmtp_p_min = 2.0\n", [], "between 0 and 1"),
        ("[tool.satyrn]\nmtp_p_min = nan\n", [], "mtp_p_min must be finite"),
        ('[tool.satyrn]\nreasoning_effort = "low"\n', [], "reasoning_effort must be xhigh or medium"),
        (
            '[tool.satyrn]\ndflash = "on"\ndrafter_path = "drafter.gguf"\nmtp = "on"\n',
            [],
            "cannot both be on",
        ),
    ],
)
def test_invalid_mtp_settings_fail_before_native_open(
    tmp_path: Path,
    toml: str,
    argv: list[str],
    match: str,
) -> None:
    with pytest.raises((ConfigurationError, TypeError, ValueError), match=match):
        resolved(tmp_path, argv, toml=toml)


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_non_finite_cli_mtp_p_min_is_unsourced(tmp_path: Path, value: str) -> None:
    with pytest.raises(ConfigurationError, match="mtp_p_min must be finite") as caught:
        resolved(tmp_path, [f"--mtp-p-min={value}"], toml="[project]\nname = 'unrelated'\n")

    assert "pyproject.toml" not in str(caught.value)


@pytest.mark.parametrize(
    "argv",
    [
        ["--builtin-mtp-draft-tokens", "-1"],
        ["--mtp", "bogus"],
        ["--reasoning-effort", "low"],
    ],
)
def test_invalid_mtp_cli_choices_are_argparse_errors(tmp_path: Path, argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        resolved(tmp_path, argv)


def test_cli_version_prints_the_package_version(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as caught:
        main(["--version"])
    assert caught.value.code == 0
    captured = capsys.readouterr()
    assert captured.out == "0.1.0\n"
    assert captured.err == ""
