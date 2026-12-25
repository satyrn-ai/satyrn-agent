"""Environment-gated Bonsai 2 9B Metal/CUDA live and reference checks."""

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
from ds4py.engine.decode import PlainStep
from ds4py.engine.events import ToolCalls
from ds4py.engine.tool_prompt import ToolDefinition
from ds4py.tui import TUI
from prompt_toolkit.output import DummyOutput

import satyrn_agent
from satyrn_agent.capabilities.think_budget import THINKING_BUDGET_CLOSE
from satyrn_agent.cli import SatyrnAgentExtension
from satyrn_agent.config import ModelFamily, SamplingOverrides, SatyrnConfig, ThinkBudgetConfig, ThinkCloseMode
from tests.conftest import assert_alignment, observe_round, prepare_chat
from tests.e2e.bonsai2_9b.corpus import Bonsai29BTarget, CorpusCase, load_bonsai2_9b_corpus
from tests.e2e.bonsai2_9b.reference import load_bonsai2_9b_reference

if TYPE_CHECKING:
    from collections.abc import Generator
    from contextlib import AbstractContextManager

    from ds4py import Session

pytestmark = pytest.mark.live


@dataclass(frozen=True, slots=True)
class Bonsai29BLiveSettings:
    model: Path
    lib: Path
    source: Path | None
    context: int
    backend: Literal["metal", "cuda"]
    target: Bonsai29BTarget


def _required(name: str) -> Path:
    value = os.environ.get(name)
    if value is None:
        pytest.skip(f"{name} is required for the Bonsai 2 9B live gate")
    return Path(value).expanduser().resolve()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _context_override() -> int:
    raw = os.environ.get("BONSAI2_9B_CONTEXT", "20480")
    try:
        value = int(raw)
    except ValueError:
        pytest.fail("BONSAI2_9B_CONTEXT must be a positive integer")
    if value <= 0:
        pytest.fail("BONSAI2_9B_CONTEXT must be a positive integer")
    return value


@pytest.fixture(scope="session")
def bonsai29b_live_settings() -> Bonsai29BLiveSettings:
    backend = os.environ.get("BONSAI2_9B_BACKEND", "metal")
    if backend not in {"metal", "cuda"}:
        pytest.fail("BONSAI2_9B_BACKEND must be metal or cuda")
    selected_backend: Literal["metal", "cuda"] = "cuda" if backend == "cuda" else "metal"
    target = load_bonsai2_9b_corpus()["targets"][selected_backend]
    model = _required("BONSAI2_9B_MODEL")
    lib = _required("SATYRN_TEST_LIB")
    actual = _sha256(model)
    if actual != target["sha256"]:
        pytest.fail(f"{model} SHA-256 is {actual}, expected Bonsai 2 9B target {target['sha256']}")
    source = os.environ.get("SATYRN_TEST_DS4_SRC")
    return Bonsai29BLiveSettings(
        model=model,
        lib=lib,
        source=Path(source).resolve() if source is not None else None,
        context=_context_override(),
        backend=selected_backend,
        target=target,
    )


def _case(name: str) -> CorpusCase:
    return {case["name"]: case for case in load_bonsai2_9b_corpus()["cases"]}[
        cast("Literal['ordinary', 'thinking', 'non-thinking', 'native-tool', 'multi-turn']", name)
    ]


def _open(settings: Bonsai29BLiveSettings, config: SatyrnConfig, *, think: int = ThinkMode.HIGH) -> Any:
    return satyrn_agent.open(
        settings.model,
        config=config,
        backend=settings.backend,
        lib=settings.lib,
        ctx=settings.context,
        seed=1,
        think=think,
    )


def _assert_identity(wrapper: satyrn_agent.SatyrnEngine, settings: Bonsai29BLiveSettings) -> None:
    assert settings.target["architecture"] == "bonsai2_9b"
    assert isinstance(wrapper.decode_step, PlainStep)
    assert wrapper._engine.native.backend == settings.backend
    assert wrapper.controller._family is ModelFamily.BONSAI2_9B
    assert wrapper.controller.mtp_visible is False
    assert wrapper.mtp_native_metrics is None
    print(
        f'{{"check":"native-identity","backend":"{settings.backend}","variant":"bonsai2_9b",'
        f'"context":{settings.context},"plain_step":true,"mtp":false}}',
        flush=True,
    )


def _run_prompt(session: Session, prompt: str, *, max_tokens: int, tools: tuple[ToolDefinition, ...] = ()) -> Any:
    prepare_chat(session, prompt, tools=tools)
    observation = observe_round(session, max_tokens=max_tokens, started=time.perf_counter())
    assert_alignment(session, observation)
    assert observation.token_ids
    return observation


def test_bonsai2_9b_live_identity_and_thinking_sampling(bonsai29b_live_settings: Bonsai29BLiveSettings) -> None:
    case = _case("thinking")
    with _open(bonsai29b_live_settings, SatyrnConfig()) as wrapper:
        session = wrapper.session()
        _assert_identity(wrapper, bonsai29b_live_settings)
        policy = session.engine.sampling_defaults
        assert policy.temperature == pytest.approx(1.0)
        assert policy.top_k == 20
        assert policy.top_p == pytest.approx(0.95)
        assert policy.min_p == pytest.approx(0.0)
        assert policy.presence_penalty == pytest.approx(1.0)
        observation = _run_prompt(session, case["prompt"], max_tokens=case["max_tokens"])
        assert observation.reason in {"stop_token", "max_tokens"}


def test_bonsai2_9b_live_non_thinking_sampling(bonsai29b_live_settings: Bonsai29BLiveSettings) -> None:
    case = _case("non-thinking")
    with _open(bonsai29b_live_settings, SatyrnConfig(), think=ThinkMode.NONE) as wrapper:
        session = wrapper.session()
        _assert_identity(wrapper, bonsai29b_live_settings)
        policy = session.engine.sampling_defaults
        assert policy.temperature == pytest.approx(0.7)
        assert policy.top_k == 20
        assert policy.top_p == pytest.approx(0.8)
        assert policy.min_p == pytest.approx(0.0)
        assert policy.presence_penalty == pytest.approx(1.5)
        observation = _run_prompt(session, case["prompt"], max_tokens=case["max_tokens"])
        assert observation.reason in {"stop_token", "max_tokens"}


def test_bonsai2_9b_live_prompt_matrix_and_multi_turn(bonsai29b_live_settings: Bonsai29BLiveSettings) -> None:
    for name in ("ordinary", "thinking"):
        case = _case(name)
        with _open(bonsai29b_live_settings, SatyrnConfig()) as wrapper:
            session = wrapper.session()
            _assert_identity(wrapper, bonsai29b_live_settings)
            observation = _run_prompt(session, case["prompt"], max_tokens=case["max_tokens"])
            assert observation.reason in {"stop_token", "max_tokens"}

    with _open(bonsai29b_live_settings, SatyrnConfig()) as wrapper:
        session = wrapper.session()
        _assert_identity(wrapper, bonsai29b_live_settings)
        _run_prompt(session, _case("multi-turn")["prompt"], max_tokens=32)
        _run_prompt(session, "And which river runs through it?", max_tokens=32)


def test_bonsai2_9b_live_native_tool_call(bonsai29b_live_settings: Bonsai29BLiveSettings) -> None:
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
    with _open(bonsai29b_live_settings, SatyrnConfig()) as wrapper:
        session = wrapper.session()
        _assert_identity(wrapper, bonsai29b_live_settings)
        observation = _run_prompt(
            session,
            _case("native-tool")["prompt"],
            max_tokens=128,
            tools=(definition,),
        )
        assert observation.reason == "tool_call_complete"
        assert any(isinstance(event, ToolCalls) for event in observation.events)


def test_bonsai2_9b_live_sampling_overrides_and_think_budget(bonsai29b_live_settings: Bonsai29BLiveSettings) -> None:
    overrides = SamplingOverrides(temperature=0.25, top_k=7, top_p=0.8, min_p=0.05)
    config = SatyrnConfig(
        sampling=overrides,
        think_budget=ThinkBudgetConfig(max_tokens=1, bias=2.0, close=ThinkCloseMode.FORCE),
    )
    with _open(bonsai29b_live_settings, config) as wrapper:
        session = wrapper.session()
        _assert_identity(wrapper, bonsai29b_live_settings)
        policy = session.engine.sampling_defaults
        assert math.isclose(policy.temperature, 0.25)
        assert policy.top_k == 7
        assert math.isclose(policy.top_p, 0.8)
        assert math.isclose(policy.min_p, 0.05)
        assert policy.presence_penalty == pytest.approx(1.0)
        observation = _run_prompt(session, _case("thinking")["prompt"], max_tokens=200)
        closing = tuple(session.engine.tokenize(THINKING_BUDGET_CLOSE, rendered=True))
        assert _contains_sequence(observation.token_ids, closing)
        assert observation.reason in {"stop_token", "max_tokens"}


def test_bonsai2_9b_live_reference_tokens(bonsai29b_live_settings: Bonsai29BLiveSettings) -> None:
    reference = load_bonsai2_9b_reference()
    if not reference["captured"]:
        pytest.skip("Bonsai 2 9B reference captures are pending")
    tolerances = reference["tolerances"]
    max_mismatches = int(tolerances["max_token_mismatches"] or 0)
    captures = {capture["prompt"]: capture for capture in reference["captures"]}
    greedy = SatyrnConfig(sampling=SamplingOverrides(temperature=0.0, top_k=0, top_p=1.0, min_p=0.0))
    for prompt in reference["prompts"]:
        capture = captures[prompt["id"]]
        think = ThinkMode.NONE if prompt["think"] == 0 else ThinkMode.HIGH
        with _open(bonsai29b_live_settings, greedy, think=think) as wrapper:
            session = wrapper.session()
            _assert_identity(wrapper, bonsai29b_live_settings)
            observation = _run_prompt(session, prompt["prompt"], max_tokens=prompt["max_tokens"])
            expected = tuple(capture["token_ids"])
            actual = observation.token_ids
            shortfall = max(0, len(expected) - len(actual))
            excess = max(0, len(actual) - len(expected))
            mismatches = (
                shortfall + excess + sum(1 for left, right in zip(actual, expected, strict=False) if left != right)
            )
            assert mismatches <= max_mismatches


@dataclass(frozen=True, slots=True)
class _RuntimeHarness:
    runtime: Any
    extension: SatyrnAgentExtension
    tui: TUI
    wrappers: list[satyrn_agent.SatyrnEngine]


def _open_runtime(
    settings: Bonsai29BLiveSettings,
    project: Path,
    monkeypatch: pytest.MonkeyPatch,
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
            str(settings.model),
            "--lib",
            str(settings.lib),
            "--backend",
            settings.backend,
            "--ctx",
            str(settings.context),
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
        ]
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


def test_bonsai2_9b_live_lifecycle_refusals_and_payload(
    bonsai29b_live_settings: Bonsai29BLiveSettings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / "README.md").write_text("Bonsai 2 9B live harness\n")
    with _open_runtime(bonsai29b_live_settings, project, monkeypatch) as harness:
        wrapper = harness.wrappers[0]
        controller = wrapper.controller
        messages: list[str] = []
        monkeypatch.setattr(harness.tui, "show_message", messages.append)

        async def dispatch(line: str) -> list[str]:
            start = len(messages)
            await harness.tui.dispatch(line)
            return messages[start:]

        async def scenario() -> None:
            _assert_identity(wrapper, bonsai29b_live_settings)
            assert isinstance(wrapper.decode_step, PlainStep)
            refused = await dispatch("/mtp on")
            assert any("Bonsai 2 9B does not support built-in MTP" in item for item in refused), refused
            refused = await dispatch("/dflash on")
            assert any("Bonsai 2 9B does not support DFlash" in item for item in refused), refused
            assert isinstance(wrapper.decode_step, PlainStep)

            await dispatch("Reply with exactly: OK")
            session = harness.runtime.model.session
            first = _last_assistant_tokens(session)
            assert first
            saved = await harness.runtime.save()
            assert saved.session_id
            await dispatch("Reply with exactly: OK")
            control = _last_assistant_tokens(session)
            assert control
            await harness.runtime.new()
            await dispatch("Reply with exactly: OK")
            assert _last_assistant_tokens(harness.runtime.model.session)
            await harness.runtime.switch(saved.session_id)
            await dispatch("Reply with exactly: OK")
            assert _last_assistant_tokens(harness.runtime.model.session) == control
            await harness.runtime.fork()
            assert controller._family is ModelFamily.BONSAI2_9B
            assert isinstance(wrapper.decode_step, PlainStep)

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
