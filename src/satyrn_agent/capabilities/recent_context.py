"""Configure the recent-context tail retained by automatic compaction."""

from __future__ import annotations

from contextvars import ContextVar
from typing import TYPE_CHECKING, cast, override

from ds4py.capabilities.compaction import LLMCompaction

from satyrn_agent.errors import ConfigurationError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ds4py.binding import MessageBinder
    from ds4py.binding_provenance import BoundMessage
    from ds4py.capabilities.compaction import CompactionReason, CompactionResult
    from ds4py.capabilities.compaction_tail import CompactionTail
    from ds4py.engine.reserve import ReserveOperations
    from ds4py.engine.session import Session
    from pydantic_ai.messages import ModelMessage

_TAIL_TOKENS: ContextVar[int | None] = ContextVar("satyrn_compaction_tail_tokens", default=None)
_HOOK_INSTALLED = False


class _ConfigWindow:
    """Expose one temporary context size to the ds4-py tail planner."""

    def __init__(self, ctx: int) -> None:
        self.ctx = ctx


class _EngineWindow:
    """Expose one temporary config to the ds4-py tail planner."""

    def __init__(self, ctx: int) -> None:
        self.config = _ConfigWindow(ctx)


class _SessionWindow:
    """Expose the real transcript with a temporary engine context size."""

    def __init__(self, session: Session, ctx: int) -> None:
        self.transcript = session.transcript
        self.engine = _EngineWindow(ctx)


class _BinderWindow:
    """Forward binder reads while the planner sees the configured tail budget."""

    def __init__(self, binder: MessageBinder, keep_recent_tokens: int) -> None:
        self._binder = binder
        self.session = _SessionWindow(binder.session, keep_recent_tokens * 10)

    def adopt(self, messages: Sequence[ModelMessage], *, publish: bool = True) -> list[ModelMessage]:
        return self._binder.adopt(messages, publish=publish)

    def records(self) -> tuple[BoundMessage, ...]:
        return self._binder.records()


def _install_plan_tail_hook() -> None:
    """Route tail planning through the configured window while one is active."""
    global _HOOK_INSTALLED  # noqa: PLW0603 - Install one process-wide planner adapter.
    if _HOOK_INSTALLED:
        return
    from ds4py.capabilities import compaction as compaction_module  # noqa: PLC0415 - Keep startup imports light.

    original = compaction_module.plan_tail

    def plan_tail(binder: MessageBinder, messages: Sequence[ModelMessage]) -> CompactionTail:
        keep_recent_tokens = _TAIL_TOKENS.get()
        if keep_recent_tokens is None:
            return original(binder, messages)
        return original(cast("MessageBinder", _BinderWindow(binder, keep_recent_tokens)), messages)

    compaction_module.__dict__["plan_tail"] = plan_tail
    _HOOK_INSTALLED = True


class RecentContextCompaction(LLMCompaction):
    """Use an explicit recent-context tail budget for one compaction owner."""

    id: str | None = "recent_context_compaction"

    def __init__(self, binder: MessageBinder, *, keep_recent_tokens: int) -> None:
        if keep_recent_tokens < 1:
            raise ConfigurationError("--compaction-keep-recent-tokens must be a positive integer")
        super().__init__(binder)
        self.keep_recent_tokens = keep_recent_tokens
        _install_plan_tail_hook()

    @override
    async def compact_messages(
        self,
        messages: list[ModelMessage],
        *,
        reason: CompactionReason,
        operations: ReserveOperations | None = None,
    ) -> CompactionResult:
        token = _TAIL_TOKENS.set(self.keep_recent_tokens)
        try:
            return await super().compact_messages(messages, reason=reason, operations=operations)
        finally:
            _TAIL_TOKENS.reset(token)
