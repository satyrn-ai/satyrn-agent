"""Built-in MTP policy, metrics, and host-driven decode step.

The native ABI is planned by Tasks 7-8 of the Bonsai plan. Satyrn declares it
optionally and never falls back to the Qwen DFlash sidecar: DFlash keeps its own
bindings, counters, and footer, while built-in MTP uses the checkpoint's own
NextN head through the new session operations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, override

from ds4py import ThinkMode

from .config import DFlashMode, ModelFamily, MTPMode, ReasoningEffort, SatyrnConfig
from .dflash import CounterRecorder, SpeculativeStep
from .errors import ConfigurationError

_BACKEND_DEFAULTS: dict[str, tuple[int, float]] = {"metal": (1, 0.6), "cuda": (3, 0.1)}
_SAMPLING_FIELDS = ("temperature", "top_k", "top_p", "min_p")

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ._native import MTPNative
    from .config import SamplingOverrides


@dataclass(frozen=True, slots=True)
class ResolvedMTPPolicy:
    """One fully resolved built-in MTP request after native model inspection."""

    mode: MTPMode
    draft_tokens: int
    p_min: float | None


@dataclass(frozen=True, slots=True)
class MTPMetrics:
    """Counters owned by built-in MTP; never shared with DFlash."""

    committed_blocks: int = 0
    drafts_offered: int = 0
    drafts_accepted: int = 0
    discarded_tails: int = 0

    @property
    def acceptance_rate(self) -> float:
        if self.drafts_offered == 0:
            return 0.0
        return self.drafts_accepted / self.drafts_offered


class MTPRecorder(CounterRecorder[MTPMetrics]):
    """MTP counters share only the recorder mechanism, never DFlash state."""

    def __init__(self) -> None:
        super().__init__(MTPMetrics())

    @override
    def _next(self, offered: int, accepted: int, *, replacement: bool, discarded: int) -> MTPMetrics:
        current = self._snapshot
        return MTPMetrics(
            committed_blocks=current.committed_blocks + 1,
            drafts_offered=current.drafts_offered + offered,
            drafts_accepted=current.drafts_accepted + accepted,
            discarded_tails=current.discarded_tails + discarded,
        )


def _resolve_bonsai2_9b_policy(config: SatyrnConfig) -> ResolvedMTPPolicy:
    if config.dflash is DFlashMode.ON:
        raise ConfigurationError("Bonsai 2 9B does not support DFlash")
    if config.drafter_path is not None:
        raise ConfigurationError("Bonsai 2 9B does not support a DFlash drafter path")
    if config.mtp is MTPMode.ON:
        raise ConfigurationError("Bonsai 2 9B does not support built-in MTP")
    return ResolvedMTPPolicy(MTPMode.OFF, 0, None)


def _resolve_bonsai25_policy(
    config: SatyrnConfig,
    *,
    backend: str,
    has_builtin_mtp: bool,
) -> ResolvedMTPPolicy:
    if config.dflash is DFlashMode.ON:
        raise ConfigurationError("Bonsai does not support DFlash")
    if config.drafter_path is not None:
        raise ConfigurationError("Bonsai does not support a DFlash drafter path")
    if config.mtp is MTPMode.OFF:
        return ResolvedMTPPolicy(MTPMode.OFF, 0, None)
    if not has_builtin_mtp:
        if config.mtp is MTPMode.ON:
            raise ConfigurationError("built-in MTP requires a loaded MTP head")
        return ResolvedMTPPolicy(MTPMode.OFF, 0, None)
    defaults = _BACKEND_DEFAULTS.get(backend)
    if defaults is None:
        if config.mtp is MTPMode.ON:
            raise ConfigurationError(f"built-in MTP requires Metal or CUDA, not {backend}")
        return ResolvedMTPPolicy(MTPMode.OFF, 0, None)
    draft_tokens, p_min = defaults
    if config.builtin_mtp_draft_tokens:
        draft_tokens = config.builtin_mtp_draft_tokens
    if config.mtp_p_min is not None:
        p_min = config.mtp_p_min
    return ResolvedMTPPolicy(MTPMode.ON, draft_tokens, p_min)


def resolve_mtp_policy(
    config: SatyrnConfig,
    *,
    backend: str,
    model_family: ModelFamily,
    has_builtin_mtp: bool,
) -> ResolvedMTPPolicy:
    """Resolve explicit and backend defaults after the native model is known.

    Bonsai never accepts the Qwen DFlash sidecar, and Qwen never enables the
    Bonsai built-in head. AUTO only disables drafting for a plain checkpoint or
    an unavailable backend; an explicit ON fails clearly instead.
    """
    if model_family is ModelFamily.BONSAI2_9B:
        return _resolve_bonsai2_9b_policy(config)
    if model_family is ModelFamily.BONSAI25:
        return _resolve_bonsai25_policy(config, backend=backend, has_builtin_mtp=has_builtin_mtp)
    if config.mtp is MTPMode.ON:
        raise ConfigurationError("built-in MTP is not supported for Qwen")
    return ResolvedMTPPolicy(MTPMode.OFF, 0, None)


def resolve_think_mode(
    config: SatyrnConfig,
    *,
    think: int,
    supports_effort: bool | None,
    model_family: ModelFamily,
) -> int:
    """Apply an explicit reasoning effort without changing unset behavior.

    ``supports_effort`` is the native chat-template capability. ``None`` means
    the optional binding is absent, which is an error only for explicit effort.
    """
    effort = config.reasoning_effort
    if effort is None:
        return int(think)
    if think == ThinkMode.NONE:
        raise ConfigurationError("reasoning effort requires thinking")
    compatible = (
        (ThinkMode.HIGH, ThinkMode.MAX) if effort is ReasoningEffort.XHIGH else (ThinkMode.HIGH, ThinkMode.MEDIUM)
    )
    if think not in compatible:
        raise ConfigurationError(f"reasoning effort conflicts with think mode {think}")
    if supports_effort is None:
        raise ConfigurationError("reasoning effort bindings are missing: ds4_engine_has_reasoning_effort")
    if not supports_effort:
        raise ConfigurationError("the loaded model does not support reasoning effort")
    if model_family is ModelFamily.QWEN4_35B and effort is ReasoningEffort.XHIGH:
        return int(ThinkMode.MAX)
    # HIGH is the default argument: MEDIUM effort still selects MEDIUM. An
    # explicit matching MAX/MEDIUM remains intact for native normalization.
    if effort is ReasoningEffort.MEDIUM and think == ThinkMode.HIGH:
        return int(ThinkMode.MEDIUM)
    return int(think)


def validate_bonsai_sampling(
    *,
    model_family: ModelFamily,
    think: int,
    sampling: SamplingOverrides,
) -> None:
    """Require a complete explicit profile for Bonsai non-thinking mode."""
    if model_family is not ModelFamily.BONSAI25 or int(think) != int(ThinkMode.NONE):
        return
    if any(getattr(sampling, name) is None for name in _SAMPLING_FIELDS):
        raise ConfigurationError("Bonsai non-thinking requires explicit temperature, top_k, top_p, and min_p")


class _MTPOps:
    """Expose the planned MTP session ABI through the shared speculative loop."""

    def __init__(self, native: MTPNative) -> None:
        self._native = native

    def draft(self, session_raw: int, anchor: int, maximum: int) -> list[int]:
        return self._native.mtp_draft(session_raw, anchor, maximum)

    def verify(self, session_raw: int, anchor: int, drafts: Sequence[int]) -> None:
        self._native.mtp_verify(session_raw, anchor, drafts)

    def select(self, session_raw: int, row: int) -> None:
        self._native.mtp_select(session_raw, row)

    def commit(self, session_raw: int, rows: int) -> None:
        self._native.mtp_commit(session_raw, rows)


class MTPStep(SpeculativeStep):
    """Built-in MTP publishing with counters that never touch DFlash metrics."""

    def __init__(
        self,
        native: MTPNative,
        *,
        draft_tokens: int = 0,
        verify_rows: int = 2,
        recorder: MTPRecorder | None = None,
    ) -> None:
        super().__init__(
            _MTPOps(native),
            draft_tokens=draft_tokens,
            verify_rows=verify_rows,
        )
        self._mtp_metrics = MTPRecorder() if recorder is None else recorder

    @property
    def metrics(self) -> MTPMetrics:
        return self._mtp_metrics.snapshot()

    @override
    def _record(self, offered: int, accepted: int, *, replacement: bool, discarded: int) -> None:
        self._mtp_metrics.committed(offered, accepted, replacement=replacement, discarded=discarded)
