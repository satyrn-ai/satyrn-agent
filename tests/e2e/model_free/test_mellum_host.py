"""Exercise the real Satyrn agent and TUI on Mellum-shaped native inputs."""

import asyncio
from pathlib import Path

import pytest
from ds4py import EngineError
from ds4py._native.fake import FAKE_EOS
from ds4py._native.fake_chat import tokenize_rendered
from ds4py.engine.decode import PlainStep
from ds4py.engine.logits import LogitsView
from ds4py.errors import StoreError
from ds4py.tui_commands import CommandError
from pydantic_ai.messages import FunctionToolCallEvent, FunctionToolResultEvent

from satyrn_agent.errors import ConfigurationError, DFlashUnavailable
from tests.e2e.model_free._harness import native_for, open_harness
from tests.e2e.model_free._native import ScenarioFakeNative
from tests.e2e.model_free.test_harness_commands import make_tui


def mellum(*answers: str) -> ScenarioFakeNative:
    return ScenarioFakeNative(
        {
            "model_family": "mellum",
            "has_dflash": False,
            "sampling_defaults": {"temperature": 1.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0},
            "script": [token for answer in answers for token in (*tokenize_rendered(answer), FAKE_EOS)],
            "calls": [],
        }
    )


@pytest.mark.parametrize(
    ("project", "flags", "expected"),
    [
        ("", [], (0.6, 20, 0.95, 0.0)),
        ("temperature = 0.4\nmin_p = 0.1\n", [], (0.4, 20, 0.95, 0.1)),
        ("top_k = 10\n", ["--temp", "0", "--top-k", "0", "--top-p", "0"], (0.0, 0, 0.0, 0.0)),
    ],
)
def test_mellum_sampling_and_streaming_reach_public_open(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    project: str,
    flags: list[str],
    expected: tuple[float, int, float, float],
) -> None:
    if project:
        (tmp_path / "pyproject.toml").write_text(f"[tool.satyrn.sampling]\n{project}")
    native = mellum("Ready")
    argv = ["--nothink", "--ctx", "32768", "--ssd-streaming", "--ssd-streaming-cache-bytes", "6442450944", *flags]
    with open_harness(tmp_path, native, argv, monkeypatch) as harness:
        model = harness.runtime.model
        assert model.session.engine.info.is_qwen4
        assert model.session.engine.info.family == "hermes"
        config = model.session.engine.config
        assert (config.ctx, config.ssd_streaming, config.ssd_streaming_cache_bytes) == (32768, True, 6 << 30)
        sampling = model.sampling
        assert (sampling.temperature, sampling.top_k, sampling.top_p, sampling.min_p) == pytest.approx(expected)
        request, _, _ = model._request_config({"temperature": 0.0, "top_p": 0.0})
        assert (request.temperature, request.top_p, request.top_k, request.min_p) == pytest.approx(
            (0.0, 0.0, expected[1], expected[3])
        )
        assert asyncio.run(harness.runtime.run("Continue")).output == "Ready"


def test_mellum_dflash_commands_and_soft_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    native = mellum("Plain text", "New identity")
    argv = ["--nothink", "--think-budget", "1"]
    with open_harness(tmp_path, native, argv, monkeypatch, interactive=True) as harness:
        tui = make_tui(harness)
        wrapper = harness.wrappers[0]
        try:
            expected = "dflash: auto/off, accept — (0/0)"
            assert isinstance(wrapper.decode_step, PlainStep)
            assert native.verify_modes == [0]
            assert tui.footer.custom["dflash"] == expected
            assert asyncio.run(harness.runtime.run("Continue")).output == "Plain text"
            tokens = harness.runtime.model.session.transcript.tokens
            with pytest.raises(DFlashUnavailable, match="DFlash requires a drafter path"):
                asyncio.run(tui.commands.execute("/dflash on"))
            assert tui.footer.custom["dflash"] == expected
            assert native.verify_modes == [0]
            assert harness.runtime.model.session.transcript.tokens == tokens
            with pytest.raises(ConfigurationError, match="built-in MTP is not supported for Mellum"):
                asyncio.run(tui.commands.execute("/mtp on"))
            assert native.verify_modes == [0]
            assert asyncio.run(tui.commands.execute("/dflash off")) == "dflash: off, accept — (0/0)"
            assert asyncio.run(tui.commands.execute("/dflash auto")) == expected
            assert "think budget 2 tokens" in str(asyncio.run(tui.commands.execute("/think-budget 2")))
            with pytest.raises(CommandError, match="Mellum supports only a soft think budget"):
                asyncio.run(tui.commands.execute("/think-budget close force"))
            assert asyncio.run(tui.commands.execute("/think-budget off")) == "think budget off"
        finally:
            tui.close()


def test_mellum_soft_budget_biases_only_thinking_and_updates_between_rounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    native = mellum(
        "<think>reasoning</think>Ready",
        "<think>more reasoning</think>Again",
        "<think>reasoning</think>Done",
    )
    end_think = tokenize_rendered("</think>")
    assert len(end_think) == 1
    native.config["end_think_tokens"] = end_think
    original = LogitsView.bias
    biases = []

    def observe(view: LogitsView, token: int, delta: float) -> None:
        biases.append((view.in_think, view.think_tokens, token, delta))
        original(view, token, delta)

    monkeypatch.setattr(LogitsView, "bias", observe)
    with open_harness(tmp_path, native, ["--think-budget", "1"], monkeypatch, interactive=True) as harness:
        tui = make_tui(harness)
        try:
            first = asyncio.run(harness.runtime.run("First")).output
            assert isinstance(first, str) and first.endswith("Ready")
            assert biases and all(
                active and count >= 1 and token == end_think[0] and delta == 2.0
                for active, count, token, delta in biases
            )
            biases.clear()
            asyncio.run(tui.commands.execute("/think-budget 4 3"))
            second = asyncio.run(harness.runtime.run("Second")).output
            assert isinstance(second, str) and second.endswith("Again")
            assert biases and all(
                active and count >= 4 and token == end_think[0] and delta == 3.0
                for active, count, token, delta in biases
            )
            biases.clear()
            asyncio.run(tui.commands.execute("/think-budget off"))
            assert (asyncio.run(harness.runtime.run("Third"))).output == "Done"
            assert not biases
        finally:
            tui.close()


@pytest.mark.parametrize("flags", [["--think-close", "force"], ["--think-until-first-write"]])
def test_mellum_rejects_forced_think_close_at_startup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flags: list[str]
) -> None:
    with (
        pytest.raises(ConfigurationError, match="Mellum supports only a soft think budget"),
        open_harness(tmp_path, mellum("Unused"), ["--think-budget", "1", *flags], monkeypatch),
    ):
        pytest.fail("opened a forced thinking policy for Mellum")


def test_mellum_default_thinking_allows_a_direct_hermes_tool_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "README.md").write_text("Mellum direct tool marker")
    call = '<tool_call>{"name":"read_file","arguments":{"path":"README.md"}}</tool_call>'
    native = mellum(call, "Read it")
    with open_harness(tmp_path, native, [], monkeypatch) as harness:
        events = []
        harness.runtime.on_event(events.append, kinds={"agent_event"})
        result = asyncio.run(harness.runtime.run("Read the README"))
    agent_events = [event.payload["event"] for event in events]
    assert any(
        isinstance(event, FunctionToolCallEvent) and event.part.tool_name == "read_file" for event in agent_events
    )
    assert any(
        isinstance(event, FunctionToolResultEvent) and event.part.tool_name == "read_file" for event in agent_events
    )
    assert result.output == "Read it"


def test_mellum_plain_answer_with_budget_is_not_treated_as_thinking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    native = mellum("Ready")
    original = LogitsView.bias
    biases: list[tuple[bool, int, int, float]] = []

    def observe(view: LogitsView, token: int, delta: float) -> None:
        biases.append((view.in_think, view.think_tokens, token, delta))
        original(view, token, delta)

    monkeypatch.setattr(LogitsView, "bias", observe)
    with open_harness(tmp_path, native, ["--think-budget", "1"], monkeypatch) as harness:
        assert asyncio.run(harness.runtime.run("Say Ready")).output == "Ready"
    assert not biases


def test_mellum_uses_the_identity_predicate_with_an_older_variant_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    native = mellum("Ready")
    native.absent.add("ds4_engine_model_variant")
    with open_harness(tmp_path, native, ["--nothink"], monkeypatch) as harness:
        assert harness.runtime.model.sampling.temperature == pytest.approx(0.6)


@pytest.mark.parametrize("variant", [7, 8])
def test_mellum_identity_predicate_wins_over_a_stale_variant_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variant: int
) -> None:
    native = mellum("Ready")
    native.bindings["ds4_engine_model_variant"] = lambda _engine: variant
    with open_harness(tmp_path, native, ["--nothink"], monkeypatch) as harness:
        sampling = harness.runtime.model.sampling
        assert (sampling.temperature, sampling.top_k, sampling.top_p, sampling.min_p) == pytest.approx(
            (0.6, 20, 0.95, 0.0)
        )


def test_mellum_rejects_reasoning_effort_even_if_native_reports_support(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    native = mellum("Unused")
    native.config["has_reasoning_effort"] = True
    with (
        pytest.raises(ConfigurationError, match="does not support reasoning effort"),
        open_harness(tmp_path, native, ["--reasoning-effort", "xhigh"], monkeypatch),
    ):
        pytest.fail("accepted reasoning effort for Mellum")


def test_mellum_stripped_history_switch_and_compaction_refusal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with open_harness(
        tmp_path,
        mellum("First answer", "Continued"),
        ["--nothink", "--think-budget", "10"],
        monkeypatch,
        interactive=True,
    ) as harness:
        runtime = harness.runtime
        tui = make_tui(harness)

        async def scenario() -> str:
            assert (await runtime.run("First")).output == "First answer"
            tokens = runtime.model.session.transcript.tokens
            messages = runtime.messages
            with pytest.raises(EngineError, match="Mellum does not support compaction"):
                await tui.commands.execute("/compact")
            assert runtime.messages == messages and runtime.model.session.transcript.tokens == tokens
            record = await runtime.save()
            assert record.payload_bytes == 0
            assert not (runtime.store.session_dir(record.session_id) / "session.kv").exists()
            await tui.commands.execute("/think-budget 23")
            await runtime.fork()
            assert "think budget 23 tokens" in str(await tui.commands.execute("/think-budget"))
            await runtime.new()
            assert "think budget 10 tokens" in str(await tui.commands.execute("/think-budget"))
            await runtime.switch(record.session_id)
            assert runtime.messages == messages
            assert not runtime.model.session.transcript.tokens
            assert (await runtime.run("Continue")).output == "Continued"
            return record.session_id

        try:
            session_id = asyncio.run(scenario())
        finally:
            tui.close()

    with open_harness(tmp_path, native_for("Unused"), ["--nothink"], monkeypatch) as other:
        original_id = other.runtime.session_id
        with pytest.raises(StoreError, match="model id 10 does not match"):
            asyncio.run(other.runtime.switch(session_id))
        assert other.runtime.session_id == original_id
