"""Emit eval telemetry on the ds4-py session event bus."""

from __future__ import annotations

from typing import TYPE_CHECKING, override

from ds4py import runtime as ds4_runtime

if TYPE_CHECKING:
    from pydantic_ai.messages import ModelResponse
    from pydantic_ai.models import ModelRequestContext
    from pydantic_ai.tools import RunContext

from ds4py.runtime import _ModelStepTrace


class _UsageModelStepTrace(_ModelStepTrace):
    """Add per-model-step token usage to the normal step trace."""

    @override
    async def after_model_request(
        self,
        ctx: RunContext[object],
        *,
        request_context: ModelRequestContext,
        response: ModelResponse,
    ) -> ModelResponse:
        del request_context
        usage = response.usage
        self._session.emit(
            "model_usage",
            run_id=ctx.run_id,
            step_index=ctx.run_step,
            usage={
                "input": usage.input_tokens,
                "output": usage.output_tokens,
                "totalTokens": usage.total_tokens,
            },
        )
        return response


def install_eval_events() -> None:
    """Install the eval usage trace adapter on the pinned ds4-py runtime."""
    if getattr(ds4_runtime, "_ModelStepTrace", None) is _UsageModelStepTrace:
        return
    ds4_runtime._ModelStepTrace = _UsageModelStepTrace  # ty: ignore[invalid-assignment]
