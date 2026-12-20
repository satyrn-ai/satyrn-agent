"""Parse the external JSON-shaped config into Satyrn's frozen domain values."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, TypeIs, cast

from .config import (
    DFlashMode,
    MTPMode,
    PrefillNumerics,
    ReasoningEffort,
    SamplingOverrides,
    SatyrnConfig,
    ThinkBudgetConfig,
    ThinkCloseMode,
)
from .errors import ConfigurationError, MissingDrafterPath

if TYPE_CHECKING:
    from ._generated.config import ConfigDocument, SamplingOverridesDocument, ThinkBudgetDocument

_CONFIG_FIELDS = {
    "dflash",
    "drafter_path",
    "draft_tokens",
    "sampling",
    "think_budget",
    "mtp",
    "builtin_mtp_draft_tokens",
    "mtp_p_min",
    "reasoning_effort",
    "prefill_numerics",
}
_SAMPLING_FIELDS = {"temperature", "top_k", "top_p", "min_p"}
_DFLASH_MODES = {"auto", "on", "off"}
_REQUIRED_DRAFTER_MESSAGE = "drafter_path is required and must be non-empty when dflash is on"
_THINK_BUDGET_FIELDS = {"max_tokens", "bias", "close", "until_first_write"}
_THINK_CLOSE_MODES = {"bias", "force"}
_MTP_MODES = {"auto", "on", "off"}
_REASONING_EFFORTS = {"xhigh", "medium"}
_PREFILL_NUMERICS = {"compensated", "rounded"}


def is_mapping(value: object) -> TypeIs[Mapping[str, object]]:
    return isinstance(value, Mapping) and all(isinstance(key, str) for key in value)


def _sampling(value: object) -> TypeIs[SamplingOverridesDocument]:
    if not is_mapping(value):
        raise TypeError("sampling must be an object")
    if unknown := set(value) - _SAMPLING_FIELDS:
        raise ConfigurationError(f"unknown sampling fields: {', '.join(sorted(unknown))}")
    for name, item in value.items():
        if item is None:
            raise TypeError(f"{name} must not be null")
    return True


def validate_think_budget_document(value: object) -> TypeIs[ThinkBudgetDocument]:
    if not is_mapping(value):
        raise TypeError("think_budget must be an object")
    if unknown := set(value) - _THINK_BUDGET_FIELDS:
        raise ConfigurationError(f"unknown think_budget fields: {', '.join(sorted(unknown))}")
    if not {"max_tokens", "bias"} <= set(value):
        raise ConfigurationError("think_budget requires max_tokens and bias")
    close = value.get("close", "bias")
    if not isinstance(close, str):
        raise TypeError("close must be a string")
    if close not in _THINK_CLOSE_MODES:
        raise ConfigurationError("close must be bias or force")
    if not isinstance(value.get("until_first_write", False), bool):
        raise TypeError("until_first_write must be a boolean")
    return True


def _mode_field(value: Mapping[str, object], field: str, allowed: Collection[str], message: str) -> None:
    if field not in value:
        return
    mode = value[field]
    if not isinstance(mode, str):
        raise TypeError(f"{field} must be a string")
    if mode not in allowed:
        raise ConfigurationError(message)


def _document(value: object) -> ConfigDocument:
    if not is_mapping(value):
        raise TypeError("config must be an object")
    if unknown := set(value) - _CONFIG_FIELDS:
        raise ConfigurationError(f"unknown config fields: {', '.join(sorted(unknown))}")
    _mode_field(value, "dflash", _DFLASH_MODES, "dflash must be auto, on, or off")
    path = value.get("drafter_path")
    if path is not None and not isinstance(path, str):
        raise TypeError("drafter_path must be a string or None")
    if isinstance(path, str) and not path.strip():
        message = _REQUIRED_DRAFTER_MESSAGE if value.get("dflash") == "on" else "drafter_path must be non-empty"
        raise MissingDrafterPath(message)
    if value.get("dflash") == "on" and path is None:
        raise MissingDrafterPath(_REQUIRED_DRAFTER_MESSAGE)
    _mode_field(value, "mtp", _MTP_MODES, "mtp must be auto, on, or off")
    if value.get("reasoning_effort") is not None:
        _mode_field(value, "reasoning_effort", _REASONING_EFFORTS, "reasoning_effort must be xhigh or medium")
    if value.get("prefill_numerics") is not None:
        _mode_field(value, "prefill_numerics", _PREFILL_NUMERICS, "prefill_numerics must be compensated or rounded")
    if "sampling" in value:
        _sampling(value["sampling"])
    if (budget := value.get("think_budget")) is not None:
        validate_think_budget_document(budget)
    return cast("ConfigDocument", value)


def config_from_dict(data: object) -> SatyrnConfig:
    """Validate an external JSON-shaped mapping before creating domain values."""
    data = _document(data)
    path = data.get("drafter_path")
    budget = data.get("think_budget")
    return SatyrnConfig(
        dflash=DFlashMode(data.get("dflash", "auto")),
        drafter_path=Path(path) if path is not None else None,
        draft_tokens=data.get("draft_tokens", 0),
        sampling=SamplingOverrides(**data.get("sampling", {})),
        think_budget=(
            None
            if budget is None
            else ThinkBudgetConfig(
                max_tokens=budget["max_tokens"],
                bias=budget["bias"],
                close=ThinkCloseMode(budget.get("close", "bias")),
                until_first_write=budget.get("until_first_write", False),
            )
        ),
        mtp=MTPMode(data.get("mtp", "auto")),
        builtin_mtp_draft_tokens=data.get("builtin_mtp_draft_tokens", 0),
        mtp_p_min=data.get("mtp_p_min"),
        reasoning_effort=(None if (effort := data.get("reasoning_effort")) is None else ReasoningEffort(effort)),
        prefill_numerics=(None if (numerics := data.get("prefill_numerics")) is None else PrefillNumerics(numerics)),
    )
