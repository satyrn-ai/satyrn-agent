from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest
from ds4py import runtime as ds4_runtime
from pydantic_ai.messages import ModelResponse
from pydantic_ai.usage import RequestUsage

from satyrn_agent.eval_events import _UsageModelStepTrace, install_eval_events

if TYPE_CHECKING:
    from ds4py import Session
    from pydantic_ai.models import ModelRequestContext
    from pydantic_ai.tools import RunContext


def test_usage_event_records_request_usage() -> None:
    install_eval_events()
    assert ds4_runtime._ModelStepTrace is _UsageModelStepTrace
    emitted: list[tuple[str, dict[str, object]]] = []

    class SessionStub:
        def emit(self, kind: str, **payload: object) -> None:
            emitted.append((kind, payload))

    trace = _UsageModelStepTrace(cast("Session", SessionStub()))
    ctx = cast("RunContext[object]", SimpleNamespace(run_id="run-1", run_step=2))
    response = ModelResponse([], usage=RequestUsage(input_tokens=10, output_tokens=5))

    result = asyncio.run(
        trace.after_model_request(
            ctx,
            request_context=cast("ModelRequestContext", object()),
            response=response,
        )
    )

    assert result is response
    assert emitted == [
        (
            "model_usage",
            {
                "run_id": "run-1",
                "step_index": 2,
                "usage": {"input": 10, "output": 5, "totalTokens": 15},
            },
        )
    ]


def test_offload_evidence_reports_backend_and_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    from satyrn_agent import eval_events

    emitted: list[tuple[str, dict[str, object]]] = []

    class SessionStub:
        def emit(self, kind: str, **payload: object) -> None:
            emitted.append((kind, payload))

    monkeypatch.setattr(eval_events, "_gpu_name", lambda backend: "NVIDIA A40" if backend == "cuda" else None)
    eval_events.emit_offload_evidence(cast("Session", SessionStub()), backend="cuda", model="qwen.gguf")
    eval_events.emit_offload_evidence(cast("Session", SessionStub()), backend="cpu", model="qwen.gguf")
    assert emitted == [
        (
            "offload_evidence",
            {
                "backend": "cuda",
                "gpu": "NVIDIA A40",
                "model": "qwen.gguf",
                "offload_state": "full",
            },
        )
    ]
