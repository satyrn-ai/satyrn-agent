from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from ds4py import runtime as ds4_runtime
from pydantic_ai.messages import ModelResponse
from pydantic_ai.usage import RequestUsage

from satyrn_agent.cli import SatyrnAgentExtension, main
from satyrn_agent.eval_events import _UsageModelStepTrace, install_eval_events

if TYPE_CHECKING:
    from ds4py import Session
    from pydantic_ai.models import ModelRequestContext
    from pydantic_ai.tools import RunContext


def test_usage_event_records_request_usage() -> None:
    install_eval_events()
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


def _headless_event_records(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
) -> list[dict[str, Any]]:
    import satyrn_agent
    from tests.e2e.model_free._harness import native_for

    native = native_for("final answer")

    def open_engine(model: str | Path = "ds4flash.gguf", **kwargs: Any) -> satyrn_agent.SatyrnEngine:
        return satyrn_agent.open(model, native=native, **kwargs)

    extension = SatyrnAgentExtension(open_engine=open_engine)
    monkeypatch.setenv("DS4PY_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    headless = ["--non-interactive", "--prompt", "hello", "--dflash", "off", "--nothink", *argv]
    assert main(headless, extension=extension) == 0
    return [
        json.loads(line)
        for path in tmp_path.glob("home/sessions/*/events.jsonl")
        for line in path.read_text().splitlines()
    ]


def test_headless_run_records_model_usage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    records = _headless_event_records(tmp_path, monkeypatch, [])
    kinds = [record["kind"] for record in records]
    assert "model_step" in kinds
    assert "model_usage" in kinds
    payload = next(record["payload"] for record in records if record["kind"] == "model_usage")
    assert set(payload) == {"step_index", "usage"}
    usage = payload["usage"]
    assert set(usage) == {"input", "output", "totalTokens"}
    assert usage["totalTokens"] == usage["input"] + usage["output"]
