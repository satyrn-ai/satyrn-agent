"""Satyrn's downstream configuration for ds4-py."""

__version__ = "0.1.0"

from .config import (
    DFlashMode,
    ModelFamily,
    MTPMode,
    PrefillNumerics,
    ReasoningEffort,
    SamplingOverrides,
    SatyrnConfig,
    ThinkBudgetConfig,
)
from .config_io import config_from_dict
from .engine import SatyrnEngine, open
from .errors import ConfigurationError, DFlashError, DFlashUnavailable, MTPError, SatyrnError
from .mtp import MTPMetrics

__all__ = [
    "ConfigurationError",
    "DFlashError",
    "DFlashMode",
    "DFlashUnavailable",
    "MTPError",
    "MTPMetrics",
    "MTPMode",
    "ModelFamily",
    "PrefillNumerics",
    "ReasoningEffort",
    "SamplingOverrides",
    "SatyrnConfig",
    "SatyrnEngine",
    "SatyrnError",
    "ThinkBudgetConfig",
    "__version__",
    "config_from_dict",
    "open",
]
