"""Opt-in Mellum Q8 host acceptance with the pruned Satyrn Metal engine."""

import asyncio
import hashlib
import os
from pathlib import Path
from typing import Any

import pytest
from ds4py import EngineError, agent_cli
from ds4py.engine.decode import PlainStep
from ds4py.errors import StoreError
from ds4py.tui import TUI
from prompt_toolkit.output import DummyOutput

import satyrn_agent
from satyrn_agent.cli import SatyrnAgentExtension
from satyrn_agent.config import SatyrnConfig
from satyrn_agent.errors import DFlashUnavailable

pytestmark = pytest.mark.live
Q8_SHA256 = "69e0ac02a16586c2c9e991f1e3b8a1eb403882e7ab9e69ea01eb23dbbbc6841f"
CACHE_BYTES = 6 << 30
PROMPT = "Reply with exactly READY and nothing else."
FOLLOWUP = "Reply with exactly AGAIN and nothing else."


@pytest.fixture(scope="module")
def mellum_model() -> Path:
    model_path = os.environ.get("SATYRN_TEST_MELLUM_MODEL")
    if model_path is None:
        pytest.skip("SATYRN_TEST_MELLUM_MODEL must point to the published Mellum Q8 artifact")
    model = Path(model_path).expanduser().resolve(strict=True)
    with model.open("rb") as file:
        assert hashlib.file_digest(file, "sha256").hexdigest() == Q8_SHA256
    return model


@pytest.fixture(scope="module")
def mellum_library() -> Path:
    lib_path = os.environ.get("SATYRN_TEST_LIB")
    if lib_path is None:
        pytest.skip("SATYRN_TEST_LIB must point to the pruned Satyrn Metal library")
    return Path(lib_path).expanduser().resolve(strict=True)


def test_streamed_mellum_public_tui_and_rendered_restore(
    mellum_model: Path, mellum_library: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DS4PY_HOME", str(tmp_path / "home"))
    wrappers: list[satyrn_agent.SatyrnEngine] = []

    def open_engine(model: str | Path = "ds4flash.gguf", **kwargs: Any) -> satyrn_agent.SatyrnEngine:
        wrapper = satyrn_agent.open(model, **kwargs)
        wrappers.append(wrapper)
        return wrapper

    extension = SatyrnAgentExtension(open_engine=open_engine)
    args = agent_cli.parser(extension).parse_args(
        [
            "--model",
            str(mellum_model),
            "--lib",
            str(mellum_library),
            "--metal",
            "--ctx",
            "32768",
            "--ssd-streaming",
            "--ssd-streaming-cache-bytes",
            str(CACHE_BYTES),
            "--nothink",
            "--temp",
            "0",
            "--tokens",
            "32",
            "--think-budget",
            "1",
        ]
    )
    extension_config = extension.resolve_extension_config(args, tmp_path)
    with agent_cli.open_runtime(args, tmp_path, extension=extension, extension_config=extension_config) as runtime:
        tui = TUI(runtime, configure_commands=extension.configure_commands, output=DummyOutput())
        session = runtime.model.session
        assert session.engine.info.is_mellum and session.engine.info.is_qwen4
        assert session.engine.config.ssd_streaming_cache_bytes == CACHE_BYTES
        assert session.engine.config.ctx == 32768
        assert not session.file_payloads_supported()
        assert isinstance(wrappers[0].decode_step, PlainStep)

        async def scenario() -> str:
            expected = "dflash: auto/off, accept — (0/0)"
            assert tui.footer.custom["dflash"] == expected
            first = (await runtime.run(PROMPT)).output
            assert isinstance(first, str) and first.strip() == "READY"
            before = session.transcript.tokens
            with pytest.raises(DFlashUnavailable, match="requires a drafter path"):
                await tui.commands.execute("/dflash on")
            with pytest.raises(EngineError, match="Mellum does not support compaction"):
                await tui.commands.execute("/compact")
            assert session.transcript.tokens == before
            assert tui.footer.custom["dflash"] == expected
            saved = await runtime.save()
            messages = runtime.messages
            assert saved.payload_bytes == 0
            assert not (runtime.store.session_dir(saved.session_id) / "session.kv").exists()
            await runtime.new()
            await runtime.switch(saved.session_id)
            assert runtime.messages == messages
            assert not session.transcript.tokens
            second = (await runtime.run(FOLLOWUP)).output
            assert isinstance(second, str) and second.strip() == "AGAIN"
            return saved.session_id

        try:
            saved_id = asyncio.run(asyncio.wait_for(scenario(), timeout=180))
        finally:
            tui.close()

    # A real stock Qwen engine, when available, must reject the Mellum record
    # against the same ABI manifest before loading its history.
    qwen = os.environ.get("SATYRN_TEST_QWEN4_MODEL")
    if qwen is not None:
        qwen_args = agent_cli.parser().parse_args(
            ["--model", qwen, "--lib", str(mellum_library), "--metal", "--ctx", "4096", "--nothink"]
        )
        with agent_cli.open_runtime(qwen_args, tmp_path) as other:
            info = other.model.session.engine.info
            assert info.model_id == 8 and info.is_qwen4 and not info.is_mellum
            original = other.session_id
            with pytest.raises(StoreError, match="model id 10 does not match"):
                asyncio.run(other.switch(saved_id))
            assert other.session_id == original


def test_mellum_native_open_refuses_a_drafter(
    mellum_model: Path,
    mellum_library: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("DS4PY_HOME", str(tmp_path / "home"))
    with pytest.raises(EngineError, match="ds4_engine_open failed"):
        satyrn_agent.open(
            mellum_model,
            config=SatyrnConfig(drafter_path=mellum_model),
            ctx=4096,
            backend="metal",
            lib=mellum_library,
        )
    assert "Mellum 2.1 has no DFlash drafter" in capfd.readouterr().err
