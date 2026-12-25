"""Environment-gated Bonsai 2.5 built-in MTP matrix.

Task 11 runs this on CUDA with a patched library. Task 10 Metal coverage
belongs to the Apple Metal handoff in #51. The portable suite never imports a
native engine, so these tests stay skipped without the explicit live
environment and must not be claimed as executed by Task 9.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import pytest
from ds4py import ThinkMode, agent_cli
from ds4py.engine.decode import DecodeStep, PlainStep
from ds4py.engine.events import ToolCalls
from ds4py.engine.tool_prompt import ToolDefinition
from ds4py.tui import TUI
from prompt_toolkit.output import DummyOutput

import satyrn_agent
from satyrn_agent.capabilities.think_budget import THINKING_BUDGET_CLOSE
from satyrn_agent.cli import SatyrnAgentExtension
from satyrn_agent.config import (
    MTPMode,
    ReasoningEffort,
    SamplingOverrides,
    SatyrnConfig,
    ThinkBudgetConfig,
    ThinkCloseMode,
)
from satyrn_agent.mtp import MTPStep
from tests.conftest import assert_alignment, observe_round, prepare_chat
from tests.e2e.bonsai25.corpus import CorpusCase, TargetIdentity, load_bonsai_corpus

if TYPE_CHECKING:
    from collections.abc import Generator
    from contextlib import AbstractContextManager

pytestmark = pytest.mark.live

_EXPLICIT_SAMPLING = SamplingOverrides(temperature=0.0, top_k=0, top_p=1.0, min_p=0.0)


@dataclass(frozen=True, slots=True)
class BonsaiLiveSettings:
    model: Path
    lib: Path
    source: Path | None
    backend: Literal["metal", "cuda"]
    target: TargetIdentity
    p_min: float | None
    profile: str
    context: int


def _required(name: str) -> Path:
    value = os.environ.get(name)
    if value is None:
        pytest.skip(f"{name} is required for the Bonsai built-in MTP live gate")
    return Path(value).expanduser().resolve()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _profile(backend: Literal["metal", "cuda"], p_min: float | None) -> str:
    if backend == "metal":
        return "metal-demo-default" if p_min is None else "metal-custom"
    if p_min == 0.0:
        return "cuda-consumer-rtx4090"
    if p_min is None:
        return "cuda-datacenter-blackwell"
    return "cuda-custom"


def _p_min_override() -> float | None:
    raw = os.environ.get("BONSAI25_MTP_P_MIN")
    if raw is None:
        return None
    value = float(raw)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        pytest.fail("BONSAI25_MTP_P_MIN must be finite and in [0, 1]")
    return value


def _context_override() -> int:
    raw = os.environ.get("BONSAI25_CONTEXT")
    if raw is None:
        return 100_000
    try:
        value = int(raw)
    except ValueError:
        pytest.fail("BONSAI25_CONTEXT must be a positive integer")
    if value <= 0:
        pytest.fail("BONSAI25_CONTEXT must be a positive integer")
    return value


@pytest.fixture(scope="session")
def bonsai_live_settings() -> BonsaiLiveSettings:
    backend = os.environ.get("BONSAI25_BACKEND", "metal")
    if backend not in {"metal", "cuda"}:
        pytest.fail("BONSAI25_BACKEND must be metal or cuda")
    corpus = load_bonsai_corpus()
    target = corpus["targets"][cast("Literal['metal', 'cuda']", backend)]
    model = _required("BONSAI25_MODEL")
    lib = _required("SATYRN_TEST_LIB")
    actual = _sha256(model)
    if actual != target["sha256"]:
        pytest.fail(f"{model} SHA-256 is {actual}, expected approved Bonsai target {target['sha256']}")
    source = os.environ.get("SATYRN_TEST_DS4_SRC")
    p_min = _p_min_override()
    return BonsaiLiveSettings(
        model=model,
        lib=lib,
        source=Path(source).resolve() if source is not None else None,
        backend=cast("Literal['metal', 'cuda']", backend),
        target=target,
        p_min=p_min,
        profile=_profile(cast("Literal['metal', 'cuda']", backend), p_min),
        context=_context_override(),
    )


def _case(name: str) -> CorpusCase:
    return {case["name"]: case for case in load_bonsai_corpus()["cases"]}[name]


def _config(settings: BonsaiLiveSettings, **overrides: Any) -> SatyrnConfig:
    values: dict[str, Any] = {
        "mtp": MTPMode.AUTO,
        "mtp_p_min": settings.p_min,
        "sampling": _EXPLICIT_SAMPLING,
    }
    values.update(overrides)
    return SatyrnConfig(**values)


def _open(settings: BonsaiLiveSettings, config: SatyrnConfig, *, think: int = ThinkMode.HIGH) -> Any:
    return satyrn_agent.open(
        settings.model,
        config=config,
        backend=settings.backend,
        lib=settings.lib,
        ctx=settings.context,
        seed=1,
        think=think,
    )


def _assert_native_identity(wrapper: satyrn_agent.SatyrnEngine, settings: BonsaiLiveSettings) -> None:
    assert isinstance(wrapper.decode_step, MTPStep)
    assert wrapper._engine.native.backend == settings.backend
    assert wrapper.mtp_native_metrics is not None
    assert settings.target["architecture"] == "bonsai25"
    policy = wrapper.controller.state.mtp_policy
    # The demo defaults differ per backend, and the consumer CUDA profile is an
    # explicit p-min override of the CUDA demo default rather than the default.
    expected = {
        "metal-demo-default": (1, 0.6),
        "cuda-datacenter-blackwell": (3, 0.1),
        "cuda-consumer-rtx4090": (3, 0.0),
    }.get(settings.profile)
    if expected is not None:
        draft_tokens, p_min = expected
        assert policy.mode is MTPMode.ON
        assert policy.draft_tokens == draft_tokens
        assert policy.p_min == pytest.approx(p_min)
    if settings.backend == "cuda":
        assert wrapper.device_compute_capability == 86
    print(
        f'{{"check":"native-identity","backend":"{settings.backend}",'
        f'"profile":"{settings.profile}","device_capability":{wrapper.device_compute_capability},'
        f'"draft_tokens":{policy.draft_tokens},"p_min":{policy.p_min},'
        f'"context":{settings.context}}}',
        flush=True,
    )


def _run_prompt(session: Any, prompt: str, *, max_tokens: int, tools: tuple[ToolDefinition, ...] = ()) -> Any:
    prepare_chat(session, prompt, tools=tools)
    observation = observe_round(session, max_tokens=max_tokens, started=time.perf_counter())
    assert_alignment(session, observation)
    assert observation.token_ids
    return observation


def test_bonsai_live_ordinary_text(bonsai_live_settings: BonsaiLiveSettings) -> None:
    case = _case("ordinary")
    with _open(bonsai_live_settings, _config(bonsai_live_settings)) as wrapper:
        session = wrapper.session()
        _assert_native_identity(wrapper, bonsai_live_settings)
        observation = _run_prompt(session, case["prompt"], max_tokens=case["max_tokens"])
        assert observation.reason in {"stop_token", "max_tokens"}


def test_bonsai_live_xhigh_and_medium_reasoning_effort(bonsai_live_settings: BonsaiLiveSettings) -> None:
    for effort, expected_think in (
        (ReasoningEffort.XHIGH, ThinkMode.HIGH),
        (ReasoningEffort.MEDIUM, ThinkMode.MEDIUM),
    ):
        case = _case("xhigh" if effort is ReasoningEffort.XHIGH else "medium")
        config = _config(bonsai_live_settings, reasoning_effort=effort)
        with _open(bonsai_live_settings, config) as wrapper:
            session = wrapper.session()
            _assert_native_identity(wrapper, bonsai_live_settings)
            assert session.engine.think == expected_think
            _run_prompt(session, case["prompt"], max_tokens=48)


def test_bonsai_live_native_tool_call(bonsai_live_settings: BonsaiLiveSettings) -> None:
    definition = ToolDefinition(
        "get_weather",
        "Return weather for one city.",
        {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
            "additionalProperties": False,
        },
    )
    with _open(bonsai_live_settings, _config(bonsai_live_settings)) as wrapper:
        session = wrapper.session()
        _assert_native_identity(wrapper, bonsai_live_settings)
        observation = _run_prompt(
            session,
            _case("native-tool")["prompt"],
            max_tokens=128,
            tools=(definition,),
        )
        assert observation.reason == "tool_call_complete"
        assert any(isinstance(event, ToolCalls) for event in observation.events)


def test_bonsai_live_multi_turn_input(bonsai_live_settings: BonsaiLiveSettings) -> None:
    with _open(bonsai_live_settings, _config(bonsai_live_settings)) as wrapper:
        session = wrapper.session()
        _assert_native_identity(wrapper, bonsai_live_settings)
        _run_prompt(session, _case("multi-turn")["prompt"], max_tokens=32)
        _run_prompt(session, "And which river runs through it?", max_tokens=32)


def test_bonsai_live_sampling_overrides_and_think_budget(
    bonsai_live_settings: BonsaiLiveSettings,
) -> None:
    overrides = SamplingOverrides(temperature=0.25, top_k=7, top_p=0.8, min_p=0.05)
    config = _config(
        bonsai_live_settings,
        sampling=overrides,
        think_budget=ThinkBudgetConfig(max_tokens=1, bias=2.0, close=ThinkCloseMode.FORCE),
    )
    with _open(bonsai_live_settings, config) as wrapper:
        session = wrapper.session()
        _assert_native_identity(wrapper, bonsai_live_settings)
        policy = session.engine.sampling_defaults
        assert math.isclose(policy.temperature, 0.25)
        assert policy.top_k == 7
        assert math.isclose(policy.top_p, 0.8)
        assert math.isclose(policy.min_p, 0.05)
        observation = _run_prompt(session, _case("xhigh")["prompt"], max_tokens=200)
        closing = tuple(session.engine.tokenize(THINKING_BUDGET_CLOSE, rendered=True))
        assert _contains_sequence(observation.token_ids, closing)
        assert observation.reason in {"stop_token", "max_tokens"}


@dataclass(frozen=True, slots=True)
class _RuntimeHarness:
    runtime: Any
    extension: SatyrnAgentExtension
    tui: TUI
    wrappers: list[satyrn_agent.SatyrnEngine]


def _open_runtime(
    bonsai_live_settings: BonsaiLiveSettings,
    project: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    extra_argv: tuple[str, ...] = (),
) -> AbstractContextManager[_RuntimeHarness]:
    from contextlib import contextmanager

    @contextmanager
    def manager() -> Generator[_RuntimeHarness]:
        monkeypatch.setenv("DS4PY_HOME", str(project / "home"))
        monkeypatch.chdir(project)
        wrappers: list[satyrn_agent.SatyrnEngine] = []

        def open_engine(model: str | Path = "bonsai.gguf", **kwargs: Any) -> satyrn_agent.SatyrnEngine:
            wrapper = satyrn_agent.open(model, **kwargs)
            wrappers.append(wrapper)
            return wrapper

        extension = SatyrnAgentExtension(open_engine=open_engine)
        argv = [
            "--model",
            str(bonsai_live_settings.model),
            "--lib",
            str(bonsai_live_settings.lib),
            "--backend",
            bonsai_live_settings.backend,
            "--mtp",
            "auto",
            "--ctx",
            str(bonsai_live_settings.context),
            "--nothink",
            "--temp",
            "0",
            "--top-k",
            "0",
            "--top-p",
            "1",
            "--min-p",
            "0",
            "--tokens",
            "16",
            "--read-only",
            *extra_argv,
        ]
        if bonsai_live_settings.p_min is not None:
            argv.extend(["--mtp-p-min", str(bonsai_live_settings.p_min)])
        args = agent_cli.parser(extension).parse_args(argv)
        extension_config = extension.resolve_extension_config(args, project)
        with agent_cli.open_runtime(
            args,
            project,
            read_only=True,
            extension=extension,
            extension_config=extension_config,
        ) as runtime:
            tui = TUI(runtime, output=DummyOutput(), configure_commands=extension.configure_commands)
            yield _RuntimeHarness(runtime, extension, tui, wrappers)

    return manager()


def test_bonsai_live_mtp_query_update_new_switch_fork_and_round_trips(
    bonsai_live_settings: BonsaiLiveSettings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / "README.md").write_text("Bonsai MTP live harness\n")
    with _open_runtime(bonsai_live_settings, project, monkeypatch) as harness:
        assert len(harness.wrappers) == 1
        wrapper = harness.wrappers[0]
        controller = wrapper.controller
        messages: list[str] = []
        monkeypatch.setattr(harness.tui, "show_message", messages.append)

        async def command(line: str) -> str:
            start = len(messages)
            await harness.tui.dispatch(line)
            feedback = messages[start:]
            assert not any(item.startswith("error:") for item in feedback), (line, feedback)
            return feedback[-1] if feedback else ""

        async def refused(line: str) -> str:
            start = len(messages)
            await harness.tui.dispatch(line)
            feedback = messages[start:]
            assert any(item.startswith("error:") for item in feedback), (line, feedback)
            return feedback[-1]

        async def prompt(text: str, expected: type[DecodeStep] = MTPStep) -> tuple[int, ...]:
            assert isinstance(wrapper.decode_step, expected)
            start = len(messages)
            await harness.tui.dispatch(text)
            feedback = messages[start:]
            assert not any(item.startswith("error:") for item in feedback), feedback
            assert _assistant_tokens(harness.runtime.model.session)
            return _last_assistant_tokens(harness.runtime.model.session)

        async def scenario() -> None:
            _assert_native_identity(wrapper, bonsai_live_settings)
            assert (await command("/mtp")).startswith("mtp: auto/on")
            assert (await command("/mtp off")).startswith("mtp: off")
            assert isinstance(controller.state.step, PlainStep)
            assert (await command("/mtp auto")).startswith("mtp: auto/on")
            assert isinstance(controller.state.step, MTPStep)

            lifecycle_prompt = _case("multi-turn")["prompt"]
            before = wrapper.mtp_native_metrics
            assert before is not None
            await prompt(lifecycle_prompt)
            after = wrapper.mtp_native_metrics
            assert after is not None
            assert after.drafts_offered > before.drafts_offered
            saved = await harness.runtime.save()
            assert saved.session_id
            control = await prompt(lifecycle_prompt)

            await command("/mtp off")
            await harness.runtime.fork()
            assert controller.state.mtp_requested is MTPMode.OFF
            assert not isinstance(controller.state.step, MTPStep)
            await prompt("Reply with exactly: DONE", PlainStep)

            await harness.runtime.new()
            assert controller.state.mtp_requested is MTPMode.AUTO
            assert isinstance(controller.state.step, MTPStep)

            await harness.runtime.switch(saved.session_id)
            assert controller.state.mtp_requested is MTPMode.AUTO
            assert isinstance(controller.state.step, MTPStep)
            refusal = await refused("/dflash on")
            assert "does not support DFlash" in refusal
            assert controller.state.mtp_requested is MTPMode.AUTO
            assert isinstance(controller.state.step, MTPStep)
            assert await prompt(lifecycle_prompt) == control
            final = wrapper.mtp_native_metrics
            assert final is not None
            assert final.drafts_offered > before.drafts_offered
            assert final.drafts_accepted > before.drafts_accepted

        asyncio.run(scenario())


def _contains_sequence(tokens: tuple[int, ...], sequence: tuple[int, ...]) -> bool:
    return any(tokens[index : index + len(sequence)] == sequence for index in range(len(tokens) - len(sequence) + 1))


def _last_assistant_tokens(session: Any) -> tuple[int, ...]:
    transcript = session.transcript
    assistant = [segment for segment in transcript.segments if segment.kind == "assistant"]
    if not assistant:
        return ()
    last = assistant[-1]
    return tuple(int(token) for token in transcript.tokens[last.start : last.end])


def _assistant_tokens(session: Any) -> tuple[int, ...]:
    transcript = session.transcript
    return tuple(
        int(token)
        for segment in transcript.segments
        if segment.kind == "assistant"
        for token in transcript.tokens[segment.start : segment.end]
    )
