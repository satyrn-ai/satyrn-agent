"""Immutable public configuration for the Satyrn engine factory."""

import math
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from .errors import ConfigurationError


class DFlashMode(StrEnum):
    AUTO = "auto"
    ON = "on"
    OFF = "off"


class MTPMode(StrEnum):
    """Built-in multi-token-prediction policy requested by the host."""

    AUTO = "auto"
    ON = "on"
    OFF = "off"


class ReasoningEffort(StrEnum):
    """Reasoning-effort values exposed by the Qwen4 and Bonsai chat templates."""

    XHIGH = "xhigh"
    MEDIUM = "medium"


class PrefillNumerics(StrEnum):
    """Bonsai 2.5 PQ2_0 TensorOps prefill numerics on Metal.

    ``COMPENSATED`` runs two products per tile to recover the activation bits
    the tensor unit drops. ``ROUNDED`` rounds each activation to 10 mantissa
    bits once and runs one faster product with up to 2^-11 relative rounding.
    """

    COMPENSATED = "compensated"
    ROUNDED = "rounded"


class ModelFamily(StrEnum):
    """Satyrn's model family, derived from the native variant identity."""

    QWEN4_35B = "qwen4_35b"
    QWEN35 = "qwen35"
    BONSAI25 = "bonsai25"
    BONSAI2_9B = "bonsai2_9b"

    @classmethod
    def from_variant(cls, variant: int) -> ModelFamily:
        """Map the rebased Qwen4=7, dense qwen35=8, Bonsai25=9, and Bonsai2 9B=10 identities.

        The rebased native header owns these values. Any other variant is an
        explicit configuration error rather than a model-family guess.
        """
        match variant:
            case 7:
                return cls.QWEN4_35B
            case 8:
                return cls.QWEN35
            case 9:
                return cls.BONSAI25
            case 10:
                return cls.BONSAI2_9B
            case _:
                raise ConfigurationError(f"unknown native model variant {variant}")


class ThinkCloseMode(StrEnum):
    BIAS = "bias"
    FORCE = "force"


def validate_integer(value: int, name: str, *, minimum: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ConfigurationError(f"{name} must be at least {minimum}")


def _finite(value: float, name: str) -> None:
    if not isinstance(value, int | float) or isinstance(value, bool):
        raise TypeError(f"{name} must be a real number")
    try:
        finite = math.isfinite(value)
    except OverflowError as error:
        raise ConfigurationError(f"{name} must be finite") from error
    if not finite:
        raise ConfigurationError(f"{name} must be finite")


def validate_think_bias(value: float) -> None:
    _finite(value, "bias")
    if value <= 0:
        raise ConfigurationError("bias must be positive")


def validate_mtp_p_min(value: float) -> None:
    _finite(value, "mtp_p_min")
    if not 0 <= value <= 1:
        raise ConfigurationError("mtp_p_min must be between 0 and 1")


@dataclass(frozen=True, slots=True)
class ThinkBudgetConfig:
    max_tokens: int
    bias: float
    close: ThinkCloseMode = ThinkCloseMode.BIAS
    until_first_write: bool = False

    def __post_init__(self) -> None:
        validate_integer(self.max_tokens, "max_tokens", minimum=1)
        validate_think_bias(self.bias)
        if not isinstance(self.close, ThinkCloseMode):
            raise ConfigurationError("close must be a ThinkCloseMode")
        if not isinstance(self.until_first_write, bool):
            raise TypeError("until_first_write must be a boolean")


@dataclass(frozen=True, slots=True)
class SamplingOverrides:
    temperature: float | None = None
    top_k: int | None = None
    top_p: float | None = None
    min_p: float | None = None

    def __post_init__(self) -> None:
        if self.temperature is not None:
            _finite(self.temperature, "temperature")
            if self.temperature < 0:
                raise ConfigurationError("temperature must be non-negative")
        if self.top_k is not None:
            validate_integer(self.top_k, "top_k", minimum=0)
        for name, value in (("top_p", self.top_p), ("min_p", self.min_p)):
            if value is None:
                continue
            _finite(value, name)
            if not 0 <= value <= 1:
                raise ConfigurationError(f"{name} must be between 0 and 1")


@dataclass(frozen=True, slots=True)
class SatyrnConfig:
    dflash: DFlashMode = DFlashMode.AUTO
    drafter_path: Path | None = None
    draft_tokens: int = 0
    sampling: SamplingOverrides = SamplingOverrides()
    think_budget: ThinkBudgetConfig | None = None
    mtp: MTPMode = MTPMode.AUTO
    builtin_mtp_draft_tokens: int = 0
    mtp_p_min: float | None = None
    reasoning_effort: ReasoningEffort | None = None
    # None keeps the native default selected by DS4_BONSAI25_MPP_ROUNDED.
    prefill_numerics: PrefillNumerics | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.dflash, DFlashMode):
            raise ConfigurationError("dflash must be a DFlashMode")
        validate_integer(self.draft_tokens, "draft_tokens", minimum=0)
        if self.drafter_path is not None and not isinstance(self.drafter_path, Path):
            raise TypeError("drafter_path must be a Path or None")
        if self.dflash is DFlashMode.ON and self.drafter_path is None:
            raise ConfigurationError("drafter_path is required when dflash is on")
        if not isinstance(self.mtp, MTPMode):
            raise ConfigurationError("mtp must be an MTPMode")
        validate_integer(self.builtin_mtp_draft_tokens, "builtin_mtp_draft_tokens", minimum=0)
        if self.mtp_p_min is not None:
            validate_mtp_p_min(self.mtp_p_min)
        if self.reasoning_effort is not None and not isinstance(self.reasoning_effort, ReasoningEffort):
            raise ConfigurationError("reasoning_effort must be a ReasoningEffort")
        if self.prefill_numerics is not None and not isinstance(self.prefill_numerics, PrefillNumerics):
            raise ConfigurationError("prefill_numerics must be a PrefillNumerics")
        if self.dflash is DFlashMode.ON and self.mtp is MTPMode.ON:
            raise ConfigurationError("dflash and mtp cannot both be on")
        if self.mtp is MTPMode.ON and self.drafter_path is not None:
            raise ConfigurationError("drafter_path must be null when mtp is on")
