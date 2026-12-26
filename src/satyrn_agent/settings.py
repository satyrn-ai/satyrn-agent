"""Resolve project and downstream CLI settings before native open."""

from __future__ import annotations

import argparse
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .config import validate_integer, validate_mtp_p_min, validate_think_bias
from .config_io import config_from_dict, is_mapping, validate_think_budget_document
from .errors import ConfigurationError, MissingDrafterPath

if TYPE_CHECKING:
    from ds4py.agent_composition import EngineOpenOptions

    from .config import SatyrnConfig


@dataclass(frozen=True, slots=True)
class ResolvedSettings:
    """A JSON-shaped mapping and the project file used for diagnostics."""

    values: dict[str, object]
    source: Path


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return number


def _non_negative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("value must be a non-negative integer")
    return number


def configure_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dflash", choices=("auto", "on", "off"))
    parser.add_argument("--drafter")
    parser.add_argument("--draft-tokens", type=_non_negative_int)
    parser.add_argument("--think-budget", type=_positive_int)
    parser.add_argument("--think-bias", type=float)
    parser.add_argument("--think-close", choices=("bias", "force"))
    parser.add_argument("--think-until-first-write", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--no-think-budget", action="store_true")
    parser.add_argument("--mtp", choices=("auto", "on", "off"))
    parser.add_argument("--builtin-mtp-draft-tokens", type=_non_negative_int)
    parser.add_argument("--mtp-p-min", type=float)
    parser.add_argument("--reasoning-effort", choices=("xhigh", "medium"))
    parser.add_argument(
        "--prompt-sequence-file",
        type=Path,
        help="Run an ordered JSON prompt list in one session; requires --non-interactive.",
    )


def _project_values(project_dir: Path) -> tuple[dict[str, object], Path]:
    source = project_dir / "pyproject.toml"
    try:
        with source.open("rb") as stream:
            document = tomllib.load(stream)
    except FileNotFoundError:
        return {}, source
    except tomllib.TOMLDecodeError as error:
        raise ConfigurationError(f"{source}: {error}") from error
    tool = document.get("tool", {})
    if not is_mapping(tool):
        raise ConfigurationError(f"{source}: tool must be a table")
    values = tool.get("satyrn", {})
    if not is_mapping(values):
        raise ConfigurationError(f"{source}: tool.satyrn must be a table")
    return dict(values), source


def _sourced_error(source: Path, error: Exception) -> ConfigurationError:
    return ConfigurationError(f"{source}: {error}")


def _resolve_path(value: object, project_dir: Path) -> object:
    if not isinstance(value, str):
        return value
    if not value.strip():
        return value
    path = Path(value).expanduser()
    return str(path if path.is_absolute() else project_dir / path)


def _merge_think_budget(args: argparse.Namespace, values: dict[str, object], source: Path) -> None:
    if args.no_think_budget and any(
        value is not None
        for value in (args.think_budget, args.think_bias, args.think_close, args.think_until_first_write)
    ):
        raise ConfigurationError("--no-think-budget conflicts with other think-budget flags")
    if args.think_budget is not None:
        validate_integer(args.think_budget, "max_tokens", minimum=1)
    project_budget = values.get("think_budget")
    if project_budget is not None:
        try:
            validate_think_budget_document(project_budget)
        except (ConfigurationError, TypeError) as error:
            raise _sourced_error(source, error) from error
    if args.no_think_budget:
        values.pop("think_budget", None)
    elif args.think_budget is not None:
        budget = dict(project_budget) if is_mapping(project_budget) else {"bias": 2.0}
        values["think_budget"] = {**budget, "max_tokens": args.think_budget}
    overrides = {
        name: value
        for name, value in (
            ("bias", args.think_bias),
            ("close", args.think_close),
            ("until_first_write", args.think_until_first_write),
        )
        if value is not None
    }
    if overrides:
        budget = values.get("think_budget")
        if not is_mapping(budget):
            raise ConfigurationError("think-budget flags require an effective think budget")
        if args.think_bias is not None:
            validate_think_bias(args.think_bias)
        values["think_budget"] = {**budget, **overrides}


def resolve_settings(args: argparse.Namespace, project_dir: Path) -> ResolvedSettings:
    """Merge and validate Satyrn-owned project and CLI values."""
    project_dir = project_dir.resolve()
    project_values, source = _project_values(project_dir)
    values = dict(project_values)
    if "drafter_path" in values:
        values["drafter_path"] = _resolve_path(values["drafter_path"], project_dir)
    if args.dflash is not None:
        values["dflash"] = args.dflash
    if args.drafter is not None:
        values["drafter_path"] = _resolve_path(args.drafter, project_dir)
    if args.draft_tokens is not None:
        values["draft_tokens"] = args.draft_tokens
    if args.mtp is not None:
        values["mtp"] = args.mtp
    if args.builtin_mtp_draft_tokens is not None:
        values["builtin_mtp_draft_tokens"] = args.builtin_mtp_draft_tokens
    if args.mtp_p_min is not None:
        validate_mtp_p_min(args.mtp_p_min)
        values["mtp_p_min"] = args.mtp_p_min
    if args.reasoning_effort is not None:
        values["reasoning_effort"] = args.reasoning_effort

    _merge_think_budget(args, values, source)
    satyrn_values = dict(values)
    satyrn_values.pop("sampling", None)
    try:
        config_from_dict(satyrn_values)
    except (ConfigurationError, TypeError) as error:
        cli_blanked_drafter = args.drafter is not None and not args.drafter.strip()
        missing_cli_drafter = isinstance(error, MissingDrafterPath) and (
            cli_blanked_drafter
            or (
                args.dflash == "on"
                and args.drafter is None
                and project_values.get("dflash") != "on"
                and "drafter_path" not in project_values
            )
        )
        if missing_cli_drafter:
            raise
        raise _sourced_error(source, error) from error
    return ResolvedSettings(values, source)


def resolve_config(options: EngineOpenOptions, extension_config: object) -> SatyrnConfig:
    """Add typed generic sampling values and validate the final merged document."""
    if isinstance(extension_config, ResolvedSettings):
        values = dict(extension_config.values)
        source: Path | None = extension_config.source
    elif is_mapping(extension_config):
        values = dict(extension_config)
        source = None
    else:
        raise TypeError("Satyrn extension config must be a mapping")
    generic_values: dict[str, object] = {}
    for name in ("temperature", "top_k", "top_p", "min_p"):
        value = getattr(options, name)
        if value is not None:
            generic_values[name] = value
    generic = config_from_dict({"sampling": generic_values}).sampling
    raw_sampling = values.get("sampling", {})
    if is_mapping(raw_sampling):
        sampling = dict(raw_sampling)
        for name in ("temperature", "top_k", "top_p", "min_p"):
            value = getattr(generic, name)
            if value is not None:
                sampling[name] = value
        values["sampling"] = sampling
    try:
        return config_from_dict(values)
    except (ConfigurationError, TypeError) as error:
        if source is None:
            raise
        raise _sourced_error(source, error) from error
