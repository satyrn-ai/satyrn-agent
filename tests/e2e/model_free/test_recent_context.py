from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import TYPE_CHECKING, cast

import ds4py
import pytest
from ds4py import ThinkMode, agent_cli
from ds4py._native.fake import FAKE_EOS, FakeNative
from ds4py._native.fake_chat import tokenize_rendered
from ds4py.binding import MessageBinder
from ds4py.capabilities.compaction import LLMCompaction
from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, UserPromptPart

from satyrn_agent.capabilities.minimum_remediations import RuntimeInputs
from satyrn_agent.capabilities.recent_context import RecentContextCompaction
from satyrn_agent.cli import SatyrnAgentExtension
from satyrn_agent.errors import ConfigurationError
from tests.e2e.model_free._harness import native_for, open_harness

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pydantic_ai.messages import ModelMessage


def _summary_script(_prompt: Sequence[int], generated: Sequence[int]) -> int:
    tokens = tokenize_rendered("durable state")
    return tokens[len(generated)] if len(generated) < len(tokens) else FAKE_EOS


def _history() -> list[ModelMessage]:
    return [
        ModelRequest([UserPromptPart("old " * 1000)]),
        ModelResponse([TextPart("old answer")]),
        ModelRequest([UserPromptPart("task")]),
        ModelResponse([TextPart("a" * 3000)]),
        ModelResponse([TextPart("b" * 3000)]),
    ]


def _compacted_messages(ctx: int, keep_recent_tokens: int | None) -> tuple[int, int, tuple[str, ...]]:
    with ds4py.open("f.gguf", ctx=ctx, think=ThinkMode.NONE, native=FakeNative(script=_summary_script)) as engine:
        binder = MessageBinder(engine.session())
        messages = _history()
        binder.prepare(messages, instructions="keep coding")
        if keep_recent_tokens is None:
            compaction: LLMCompaction = LLMCompaction(binder)
        else:
            compaction = RecentContextCompaction(binder, keep_recent_tokens=keep_recent_tokens)
        result = asyncio.run(compaction.compact_messages(messages, reason="manual"))
        return result.dropped, result.kept, tuple(type(part).__name__ for part in messages[0].parts)


def test_recent_context_retains_more_recent_history_than_default() -> None:
    recent_dropped, recent_kept, parts = _compacted_messages(16384, 8000)
    default_dropped, default_kept, _ = _compacted_messages(16384, None)

    assert parts[0] == "UserPromptPart"
    assert recent_kept > default_kept
    assert recent_dropped < default_dropped


def test_recent_context_requires_positive_window() -> None:
    with ds4py.open("f.gguf", ctx=16384, think=ThinkMode.NONE, native=FakeNative()) as engine:
        binder = MessageBinder(engine.session())
        with pytest.raises(ConfigurationError, match="positive integer"):
            RecentContextCompaction(binder, keep_recent_tokens=0)


def _resolve_inputs(tmp_path: Path, argv: list[str]) -> RuntimeInputs:
    extension = SatyrnAgentExtension()
    args = agent_cli.parser(extension).parse_args(argv)
    extension.resolve_extension_config(args, tmp_path)
    assert isinstance(extension._runtime_inputs, RuntimeInputs)
    return extension._runtime_inputs


def test_compaction_window_parses_and_defaults_to_none(tmp_path: Path) -> None:
    configured = _resolve_inputs(tmp_path, ["--compaction-keep-recent-tokens", "8000"])
    default = _resolve_inputs(tmp_path, [])

    assert configured.compaction_keep_recent_tokens == 8000
    assert default.compaction_keep_recent_tokens is None


@pytest.mark.parametrize("value", ["0", "-1", "not-a-number"])
def test_compaction_window_rejects_invalid_values(tmp_path: Path, value: str) -> None:
    with pytest.raises(ConfigurationError, match="positive integer"):
        _resolve_inputs(tmp_path, ["--compaction-keep-recent-tokens", value])


def test_compaction_window_rejects_rolling_context(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="context-strategy compaction"):
        _resolve_inputs(
            tmp_path,
            ["--context-strategy", "rolling", "--compaction-keep-recent-tokens", "8000"],
        )


def _event_logs(root: Path) -> list[dict[str, object]]:
    return [
        cast("dict[str, object]", json.loads(line))
        for path in sorted(root.glob("home/sessions/*/events.jsonl"))
        for line in path.read_text(encoding="utf-8").splitlines()
    ]


def test_compaction_window_is_registered_and_reported(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with open_harness(
        tmp_path,
        native_for("answer"),
        [
            "--dflash",
            "off",
            "--nothink",
            "--no-context-files",
            "--no-skills",
            "--compaction-keep-recent-tokens",
            "8000",
        ],
        monkeypatch,
    ) as harness:
        compactor = harness.runtime.components.compactor
        assert isinstance(compactor, RecentContextCompaction)
        assert compactor.keep_recent_tokens == 8000
        assert harness.runtime.model.context_owner is compactor

    records = _event_logs(tmp_path)
    configuration = next(
        cast("dict[str, object]", record["payload"])
        for record in records
        if record["kind"] == "configuration_effective"
    )
    assert configuration["compaction_keep_recent_tokens"] == 8000
    capabilities = [
        cast("dict[str, object]", record["payload"]) for record in records if record["kind"] == "capability_registered"
    ]
    assert any(item["capability"] == "recent_context_compaction" for item in capabilities)
    assert not any(item["capability"] == "LLMCompaction" for item in capabilities)


def test_default_compaction_configuration_is_unchanged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with open_harness(
        tmp_path,
        native_for("answer"),
        ["--dflash", "off", "--nothink", "--no-context-files", "--no-skills"],
        monkeypatch,
    ) as harness:
        assert type(harness.runtime.components.compactor) is LLMCompaction

    records = _event_logs(tmp_path)
    configuration = next(
        cast("dict[str, object]", record["payload"])
        for record in records
        if record["kind"] == "configuration_effective"
    )
    assert "compaction_keep_recent_tokens" not in configuration
    capabilities = [
        cast("dict[str, object]", record["payload"]) for record in records if record["kind"] == "capability_registered"
    ]
    assert any(item["capability"] == "LLMCompaction" for item in capabilities)


def test_compaction_window_must_fit_inside_the_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with (
        pytest.raises(ConfigurationError, match="smaller than the context window"),
        open_harness(
            tmp_path,
            native_for("answer"),
            [
                "--dflash",
                "off",
                "--nothink",
                "--ctx",
                "8000",
                "--compaction-keep-recent-tokens",
                "8000",
            ],
            monkeypatch,
        ),
    ):
        pass
