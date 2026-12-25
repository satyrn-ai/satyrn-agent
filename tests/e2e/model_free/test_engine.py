from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest
from ds4py import EngineError, ThinkMode
from ds4py._native.protocol import SessionHandle
from ds4py.engine.decode import PlainStep
from ds4py.engine.decode import SpeculativeStep as Ds4SpeculativeStep

import satyrn_agent
from satyrn_agent._native import CtypesDFlashNative
from satyrn_agent.config import (
    DFlashMode,
    ModelFamily,
    MTPMode,
    PrefillNumerics,
    ReasoningEffort,
    SamplingOverrides,
    SatyrnConfig,
    ThinkBudgetConfig,
)
from satyrn_agent.dflash import DFlashMetrics, DFlashStep, Recorder
from satyrn_agent.errors import (
    ConfigurationError,
    DFlashError,
    DFlashUnavailable,
    MTPError,
)
from satyrn_agent.mtp import MTPMetrics, MTPStep, resolve_think_mode
from tests.abnormal._decode_helpers import FakeMTPNative, make_decode
from tests.e2e.model_free._harness import native_for_dflash
from tests.e2e.model_free._native import ScenarioFakeNative


def test_dflash_steps_share_only_an_explicit_recorder() -> None:
    native = ScenarioFakeNative({"script": [10], "calls": []})
    adapter = CtypesDFlashNative(native)
    recorder = Recorder()
    first = DFlashStep(adapter, recorder=recorder)
    second = DFlashStep(adapter, recorder=recorder)
    independent = DFlashStep(adapter)

    recorder.committed(4, 3, replacement=True, discarded=1)

    expected = DFlashMetrics(
        committed_blocks=1,
        drafts_offered=4,
        drafts_accepted=3,
        replacement_anchors=1,
        discarded_tails=1,
    )
    assert first.metrics == expected
    assert second.metrics == expected
    assert independent.metrics == DFlashMetrics()


def _host_step(kind: str, native: FakeMTPNative) -> DFlashStep | MTPStep:
    if kind == "dflash":
        return DFlashStep(native)
    return MTPStep(native)


@pytest.mark.parametrize("kind", ["dflash", "mtp"])
@pytest.mark.parametrize("presence_penalty", [1.5, -0.5])
def test_host_speculative_presence_uses_plain_decode(kind: str, presence_penalty: float) -> None:
    fixture = make_decode([10, 11], max_tokens=2, presence_penalty=presence_penalty)
    native = FakeMTPNative(fixture.session, [11])
    step = _host_step(kind, native)

    step.run(cast("SessionHandle", fixture.session), fixture.ctx)

    assert fixture.transcript.tokens == (10, 11)
    assert fixture.session.evaluated == [10, 11]
    assert fixture.session.noted == [10, 11]
    assert fixture.ctx.reason == "max_tokens"
    assert native.calls == []
    assert step.metrics.committed_blocks == 0


@pytest.mark.parametrize("kind", ["dflash", "mtp"])
def test_host_speculative_presence_stops_before_plain_delegation(kind: str) -> None:
    fixture = make_decode([10], max_tokens=1, presence_penalty=1.5)
    native = FakeMTPNative(fixture.session, [11])
    step = _host_step(kind, native)

    step.run(cast("SessionHandle", fixture.session), fixture.ctx)

    assert fixture.transcript.tokens == (10,)
    assert fixture.session.evaluated == [10]
    assert fixture.session.noted == [10]
    assert fixture.ctx.reason == "max_tokens"
    assert native.calls == []
    assert step.metrics.committed_blocks == 0


@pytest.mark.parametrize("kind", ["dflash", "mtp"])
def test_host_speculative_zero_presence_keeps_draft_path(kind: str) -> None:
    fixture = make_decode([10, 11], max_tokens=2)
    native = FakeMTPNative(fixture.session, [11])
    step = _host_step(kind, native)

    step.run(cast("SessionHandle", fixture.session), fixture.ctx)

    assert fixture.transcript.tokens == (10, 11)
    assert any(call[0] == "draft" for call in native.calls)
    assert step.metrics.committed_blocks == 1


@pytest.mark.parametrize("kind", ["dflash", "mtp"])
def test_host_speculative_cancel_before_anchor_is_a_noop(kind: str) -> None:
    fixture = make_decode([], cancelled=lambda: True, presence_penalty=1.5)
    native = FakeMTPNative(fixture.session)
    step = _host_step(kind, native)

    step.run(cast("SessionHandle", fixture.session), fixture.ctx)

    assert fixture.transcript.tokens == ()
    assert fixture.session.sampled == []
    assert native.calls == []
    assert fixture.ctx.reason is None


def test_close_preserves_last_resolved_step_and_metrics() -> None:
    native = native_for_dflash("alpha beta")
    wrapper = satyrn_agent.open(
        "scenario.gguf",
        config=SatyrnConfig(dflash=DFlashMode.OFF, drafter_path=Path("drafter.gguf")),
        native=native,
    )
    wrapper.session()
    wrapper.controller.set_dflash("on")
    last_step = wrapper.controller.state.step
    wrapper.controller.state.recorder.committed(4, 2, replacement=False, discarded=2)

    wrapper.close()

    assert wrapper.decode_step is last_step
    assert wrapper.dflash_metrics == DFlashMetrics(
        committed_blocks=1,
        drafts_offered=4,
        drafts_accepted=2,
        replacement_anchors=0,
        discarded_tails=2,
    )


def test_close_after_policy_failure_reports_no_resolved_step() -> None:
    native = ScenarioFakeNative({"script": [10], "calls": [], "has_dflash": False})
    wrapper = satyrn_agent.open(
        "scenario.gguf",
        config=SatyrnConfig(dflash=DFlashMode.ON, drafter_path=Path("drafter.gguf")),
        native=native,
    )

    with pytest.raises(DFlashUnavailable, match="loaded drafter"):
        wrapper.session()

    assert wrapper.decode_step is None


def test_first_only_session_close_and_closed_error() -> None:
    native = ScenarioFakeNative({"script": [10], "calls": []})
    wrapper = satyrn_agent.open("scenario.gguf", config=SatyrnConfig(dflash=DFlashMode.OFF), native=native)
    with pytest.raises(EngineError, match="session is not configured"):
        _ = wrapper.controller
    wrapper.session()

    with pytest.raises(EngineError, match="one session per engine"):
        wrapper.session()

    wrapper.close()
    wrapper.close()
    with pytest.raises(EngineError, match="engine is closed"):
        wrapper.session()


def test_failed_session_setup_closes_wrapper() -> None:
    native = ScenarioFakeNative(
        {
            "script": [10],
            "calls": [{"op": "sampling_defaults", "values": [1, 0, 1, 0], "nonfinite": True}],
        }
    )
    wrapper = satyrn_agent.open("scenario.gguf", config=SatyrnConfig(dflash=DFlashMode.OFF), native=native)

    with pytest.raises(DFlashError, match="invalid sampling defaults"):
        wrapper.session()

    with pytest.raises(EngineError, match="engine is closed"):
        wrapper.session()


def test_close_failure_does_not_replace_session_setup_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native = ScenarioFakeNative(
        {
            "script": [10],
            "calls": [{"op": "sampling_defaults", "values": [1, 0, 1, 0], "nonfinite": True}],
        }
    )
    wrapper = satyrn_agent.open("scenario.gguf", config=SatyrnConfig(dflash=DFlashMode.OFF), native=native)

    def fail_close() -> None:
        raise RuntimeError("close injected")

    monkeypatch.setattr(wrapper._engine, "close", fail_close)
    with pytest.raises(DFlashError, match="invalid sampling defaults") as caught:
        wrapper.session()

    assert caught.value.__notes__ == [
        "Satyrn engine close failed after session setup error: RuntimeError: close injected"
    ]


# --- Built-in MTP policy and reasoning effort --------------------------------

_MTP_BINDINGS = {
    "ds4_engine_model_variant",
    "ds4_engine_has_reasoning_effort",
    "ds4_engine_has_builtin_mtp",
    "ds4_engine_builtin_mtp_verify_rows",
    "ds4_session_builtin_mtp_configure",
    "ds4_session_builtin_mtp_draft",
    "ds4_session_builtin_mtp_verify",
    "ds4_session_builtin_mtp_verify_select",
    "ds4_session_builtin_mtp_verify_commit",
    "ds4_session_builtin_mtp_metrics",
}


def bonsai_native(*, has_head: bool = True, effort: bool = True, backend: str = "metal") -> ScenarioFakeNative:
    return ScenarioFakeNative(
        {
            "script": [10],
            "calls": [],
            "model_family": "bonsai25",
            "has_builtin_mtp": has_head,
            "mtp_verify_rows": 2,
            "has_reasoning_effort": effort,
        },
        backend,
    )


def bonsai9b_native(*, effort: bool = False, backend: str = "metal") -> ScenarioFakeNative:
    return ScenarioFakeNative(
        {
            "script": [10],
            "calls": [],
            "model_family": "bonsai2_9b",
            "has_builtin_mtp": True,
            "mtp_verify_rows": 2,
            "has_reasoning_effort": effort,
        },
        backend,
    )


def test_bonsai2_9b_selects_plain_step_without_mtp_bindings() -> None:
    native = bonsai9b_native()
    native.absent.update(_MTP_BINDINGS - {"ds4_engine_model_variant", "ds4_engine_has_reasoning_effort"})
    wrapper = satyrn_agent.open("scenario.gguf", config=SatyrnConfig(), native=native)

    wrapper.session()

    assert isinstance(wrapper.decode_step, PlainStep)
    assert not {"has_builtin_mtp", "mtp_verify_rows", "configure_mtp"}.intersection(
        call["op"] for call in native.call_log
    )
    assert wrapper.controller.mtp_visible is False


@pytest.mark.parametrize("mode", [MTPMode.AUTO, MTPMode.OFF])
def test_bonsai2_9b_auto_and_off_stay_plain_and_hide_mtp_status(mode: MTPMode) -> None:
    native = bonsai9b_native()
    wrapper = satyrn_agent.open("scenario.gguf", config=SatyrnConfig(mtp=mode), native=native)

    wrapper.session()

    assert isinstance(wrapper.decode_step, PlainStep)
    assert wrapper.controller.mtp_visible is False


def test_bonsai2_9b_explicit_mtp_on_fails_before_generation() -> None:
    native = bonsai9b_native()

    with pytest.raises(ConfigurationError, match="Bonsai 2 9B does not support built-in MTP"):
        satyrn_agent.open("scenario.gguf", config=SatyrnConfig(mtp=MTPMode.ON), native=native).session()


def test_bonsai2_9b_runtime_mtp_on_is_rejected_without_mutating_state() -> None:
    native = bonsai9b_native()
    wrapper = satyrn_agent.open("scenario.gguf", config=SatyrnConfig(), native=native)
    wrapper.session()
    previous = wrapper.decode_step

    with pytest.raises(ConfigurationError, match="Bonsai 2 9B does not support built-in MTP"):
        wrapper.controller.set_mtp("on")

    assert wrapper.decode_step is previous
    assert isinstance(wrapper.decode_step, PlainStep)


def test_bonsai2_9b_dflash_configuration_and_runtime_are_rejected() -> None:
    native = bonsai9b_native()

    with pytest.raises(ConfigurationError, match="Bonsai 2 9B does not support DFlash"):
        satyrn_agent.open(
            "scenario.gguf",
            config=SatyrnConfig(dflash=DFlashMode.ON, drafter_path=Path("drafter.gguf")),
            native=native,
        ).session()

    with pytest.raises(ConfigurationError, match="Bonsai 2 9B does not support a DFlash drafter path"):
        satyrn_agent.open(
            "scenario.gguf",
            config=SatyrnConfig(drafter_path=Path("drafter.gguf")),
            native=native,
        ).session()

    native = bonsai9b_native()
    wrapper = satyrn_agent.open("scenario.gguf", config=SatyrnConfig(), native=native)
    wrapper.session()
    previous = wrapper.decode_step
    with pytest.raises(DFlashUnavailable, match="Bonsai 2 9B does not support DFlash"):
        wrapper.controller.set_dflash("on")
    assert wrapper.decode_step is previous


def test_bonsai2_9b_thinking_sampling_defaults() -> None:
    native = bonsai9b_native()
    wrapper = satyrn_agent.open("scenario.gguf", config=SatyrnConfig(), native=native, think=ThinkMode.HIGH)

    session = wrapper.session()

    policy = session.engine.sampling_defaults
    assert policy.temperature == pytest.approx(1.0)
    assert policy.top_k == 20
    assert policy.top_p == pytest.approx(0.95)
    assert policy.min_p == pytest.approx(0.0)
    assert policy.presence_penalty == pytest.approx(1.0)


def test_bonsai2_9b_wrapper_sampling_defaults_follow_public_think_change() -> None:
    native = bonsai9b_native()
    wrapper = satyrn_agent.open("scenario.gguf", config=SatyrnConfig(), native=native, think=ThinkMode.HIGH)

    session = wrapper.session()
    session.set_think(ThinkMode.NONE)

    policy = wrapper.sampling_defaults
    assert policy.temperature == pytest.approx(0.7)
    assert policy.top_k == 20
    assert policy.top_p == pytest.approx(0.8)
    assert policy.min_p == pytest.approx(0.0)
    assert policy.presence_penalty == pytest.approx(1.5)

    session.set_think(ThinkMode.HIGH)
    policy = wrapper.sampling_defaults
    assert policy.temperature == pytest.approx(1.0)
    assert policy.top_k == 20
    assert policy.top_p == pytest.approx(0.95)
    assert policy.min_p == pytest.approx(0.0)
    assert policy.presence_penalty == pytest.approx(1.0)


def test_bonsai2_9b_non_thinking_sampling_defaults_without_explicit_profile() -> None:
    native = bonsai9b_native()
    wrapper = satyrn_agent.open("scenario.gguf", config=SatyrnConfig(), native=native, think=ThinkMode.NONE)

    session = wrapper.session()

    policy = session.engine.sampling_defaults
    assert policy.temperature == pytest.approx(0.7)
    assert policy.top_k == 20
    assert policy.top_p == pytest.approx(0.8)
    assert policy.min_p == pytest.approx(0.0)
    assert policy.presence_penalty == pytest.approx(1.5)


def test_bonsai2_9b_explicit_sampling_overrides_preserve_zero_and_presence_default() -> None:
    native = bonsai9b_native()
    config = SatyrnConfig(
        sampling=SamplingOverrides(temperature=0.0, top_k=0, top_p=0.0, min_p=0.0),
    )
    wrapper = satyrn_agent.open("scenario.gguf", config=config, native=native, think=ThinkMode.NONE)

    session = wrapper.session()

    policy = session.engine.sampling_defaults
    assert (policy.temperature, policy.top_k, policy.top_p, policy.min_p) == (0.0, 0, 0.0, 0.0)
    assert policy.presence_penalty == pytest.approx(1.5)


def test_bonsai2_9b_think_budget_keeps_sampling_profile() -> None:
    native = bonsai9b_native()
    config = SatyrnConfig(think_budget=ThinkBudgetConfig(max_tokens=32, bias=2.0))
    wrapper = satyrn_agent.open("scenario.gguf", config=config, native=native, think=ThinkMode.HIGH)

    session = wrapper.session()

    policy = session.engine.sampling_defaults
    assert policy.temperature == pytest.approx(1.0)
    assert policy.presence_penalty == pytest.approx(1.0)


def test_bonsai2_9b_reasoning_effort_is_rejected_but_unset_works() -> None:
    native = bonsai9b_native()

    with pytest.raises(ConfigurationError, match="does not support reasoning effort"):
        satyrn_agent.open(
            "scenario.gguf",
            config=SatyrnConfig(reasoning_effort=ReasoningEffort.XHIGH),
            native=native,
        ).session()

    native = bonsai9b_native()
    wrapper = satyrn_agent.open("scenario.gguf", config=SatyrnConfig(), native=native, think=ThinkMode.HIGH)
    session = wrapper.session()
    assert session.engine.think == ThinkMode.HIGH
    assert wrapper.controller.mtp_visible is False


def test_bonsai_mtp_auto_installs_an_mtp_step_and_configures_native() -> None:
    native = bonsai_native()
    wrapper = satyrn_agent.open("scenario.gguf", config=SatyrnConfig(), native=native)

    wrapper.session()

    assert isinstance(wrapper.decode_step, MTPStep)
    assert {"op": "configure_mtp", "mode": 2, "draft_tokens": 1, "p_min": 0.6} in native.call_log
    assert native.verify_modes == []
    assert {"op": "model_family", "family": "bonsai25"} in native.call_log
    assert {"op": "has_builtin_mtp", "value": 1} in native.call_log


def test_bonsai_cuda_default_configures_three_drafts_at_point_one() -> None:
    native = bonsai_native(backend="cuda")
    wrapper = satyrn_agent.open("scenario.gguf", config=SatyrnConfig(), native=native, backend="cuda")

    wrapper.session()

    assert isinstance(wrapper.decode_step, MTPStep)
    assert {"op": "configure_mtp", "mode": 2, "draft_tokens": 3, "p_min": 0.1} in native.call_log


def test_bonsai_mtp_auto_without_a_head_stays_plain() -> None:
    native = bonsai_native(has_head=False)
    wrapper = satyrn_agent.open("scenario.gguf", config=SatyrnConfig(), native=native)

    wrapper.session()

    assert isinstance(wrapper.decode_step, PlainStep)
    assert {"op": "configure_mtp", "mode": 0, "draft_tokens": 0, "p_min": 0.0} in native.call_log


def test_stock_qwen4_variant_stays_on_plain_decode_without_mtp() -> None:
    native = ScenarioFakeNative({"script": [10], "calls": []})
    native.bindings["ds4_engine_model_variant"] = lambda _engine: 8

    with satyrn_agent.open("scenario.gguf", native=native) as wrapper:
        wrapper.session()

        assert isinstance(wrapper.decode_step, PlainStep)
        assert not {"has_builtin_mtp", "mtp_verify_rows", "configure_mtp"}.intersection(
            call["op"] for call in native.call_log
        )


def test_bonsai_variant_uses_builtin_mtp_on_metal() -> None:
    native = ScenarioFakeNative({"script": [10], "calls": [], "has_builtin_mtp": True})
    native.bindings["ds4_engine_model_variant"] = lambda _engine: 9

    with satyrn_agent.open("scenario.gguf", native=native, backend="metal") as wrapper:
        wrapper.session()

        assert isinstance(wrapper.decode_step, MTPStep)


def test_older_qwen_library_keeps_auto_dflash_and_ignores_absent_mtp_bindings() -> None:
    native = native_for_dflash("alpha beta")
    native.absent.update(_MTP_BINDINGS)
    wrapper = satyrn_agent.open(
        "scenario.gguf",
        config=SatyrnConfig(dflash=DFlashMode.AUTO, drafter_path=Path("drafter.gguf")),
        native=native,
    )

    session = wrapper.session()

    assert isinstance(wrapper.decode_step, DFlashStep)
    policy = session.engine.sampling_defaults
    assert policy.temperature == pytest.approx(0.7)
    assert policy.top_k == 20
    assert policy.top_p == pytest.approx(0.95)
    assert policy.min_p == pytest.approx(0.05)


def test_qwen_dflash_on_does_not_report_mtp_bindings_as_missing_dflash() -> None:
    native = native_for_dflash("alpha beta")
    native.absent.update(_MTP_BINDINGS)
    wrapper = satyrn_agent.open(
        "scenario.gguf",
        config=SatyrnConfig(dflash=DFlashMode.ON, drafter_path=Path("drafter.gguf")),
        native=native,
    )

    wrapper.session()

    assert isinstance(wrapper.decode_step, DFlashStep)


def test_qwen_explicit_mtp_on_fails_before_generation() -> None:
    native = ScenarioFakeNative({"script": [10], "calls": []})

    with pytest.raises(ConfigurationError, match="not supported for Qwen"):
        satyrn_agent.open("scenario.gguf", config=SatyrnConfig(mtp=MTPMode.ON), native=native).session()


def test_qwen4_embedded_mtp_selects_native_step_when_supported() -> None:
    native = ScenarioFakeNative({"script": [10], "calls": [], "model_family": "qwen4_35b"})
    wrapper = satyrn_agent.open("scenario.gguf", native=native, embedded_mtp=True)

    wrapper.session()

    assert isinstance(wrapper.decode_step, Ds4SpeculativeStep)
    assert wrapper.dflash_metrics is None
    assert wrapper.mtp_metrics is None
    assert wrapper.mtp_native_metrics is None


def test_qwen4_embedded_mtp_still_rejects_satyrn_mtp_on() -> None:
    native = ScenarioFakeNative({"script": [10], "calls": [], "model_family": "qwen4_35b"})

    with pytest.raises(ConfigurationError, match="not supported for Qwen"):
        satyrn_agent.open(
            "scenario.gguf",
            native=native,
            config=SatyrnConfig(mtp=MTPMode.ON),
            embedded_mtp=True,
        ).session()


@pytest.mark.parametrize("common_only", [False, True])
@pytest.mark.parametrize("missing", ["symbol", "capacity"])
def test_qwen4_embedded_mtp_missing_capabilities_stay_plain(missing: str, common_only: bool) -> None:
    native = ScenarioFakeNative({"script": [10], "calls": [], "model_family": "qwen4_35b"})
    if common_only:
        native.absent.add("ds4_engine_model_variant")
    if missing == "symbol":
        native._info = replace(native._info, has_speculative=False)
    else:
        native._info = replace(native._info, mtp_draft_tokens=1)
    wrapper = satyrn_agent.open("scenario.gguf", native=native, embedded_mtp=True)

    wrapper.session()

    assert isinstance(wrapper.decode_step, PlainStep)


def test_common_only_qwen4_embedded_mtp_selects_native_step() -> None:
    native = ScenarioFakeNative({"script": [10], "calls": [], "model_family": "qwen4_35b"})
    native.absent.add("ds4_engine_model_variant")
    wrapper = satyrn_agent.open("scenario.gguf", native=native, embedded_mtp=True)

    wrapper.session()

    assert isinstance(wrapper.decode_step, Ds4SpeculativeStep)


def test_qwen4_uses_native_sampling_defaults_without_legacy_merge() -> None:
    native = ScenarioFakeNative({"script": [10], "calls": [], "model_family": "qwen4_35b"})
    wrapper = satyrn_agent.open("scenario.gguf", native=native, think=ThinkMode.NONE)

    session = wrapper.session()
    policy = session.engine.sampling_defaults

    assert policy.temperature == pytest.approx(0.7)
    assert policy.top_k == 20
    assert policy.top_p == pytest.approx(0.8)
    assert policy.min_p == 0.0
    assert policy.presence_penalty == 1.5
    session.set_think(ThinkMode.HIGH)
    assert session.engine.sampling_defaults.presence_penalty == 0.0
    assert not any(call["op"] == "sampling_defaults" for call in native.call_log)


def test_common_only_qwen4_uses_engine_identity() -> None:
    native = ScenarioFakeNative({"script": [10], "calls": [], "model_family": "qwen4_35b"})
    native.absent.add("ds4_engine_model_variant")
    wrapper = satyrn_agent.open("scenario.gguf", native=native, think=ThinkMode.NONE)

    session = wrapper.session()
    policy = session.engine.sampling_defaults

    assert policy.temperature == pytest.approx(0.7)
    assert policy.top_k == 20
    assert policy.top_p == pytest.approx(0.8)
    assert policy.presence_penalty == 1.5
    assert not any(call["op"] == "sampling_defaults" for call in native.call_log)


def test_qwen4_preserves_explicit_zero_sampling_overrides() -> None:
    native = ScenarioFakeNative({"script": [10], "calls": [], "model_family": "qwen4_35b"})
    config = SatyrnConfig(
        sampling=SamplingOverrides(temperature=0.0, top_k=0, top_p=0.0, min_p=0.0),
    )
    wrapper = satyrn_agent.open("scenario.gguf", native=native, config=config, think=ThinkMode.NONE)

    session = wrapper.session()
    policy = session.engine.sampling_defaults
    assert (policy.temperature, policy.top_k, policy.top_p, policy.min_p) == (0.0, 0, 0.0, 0.0)

    session.set_think(ThinkMode.HIGH)
    policy = session.engine.sampling_defaults
    assert (policy.temperature, policy.top_k, policy.top_p, policy.min_p) == (0.0, 0, 0.0, 0.0)


def test_bonsai_dflash_configuration_fails_before_generation() -> None:
    native = bonsai_native()

    with pytest.raises(ConfigurationError, match="does not support DFlash"):
        satyrn_agent.open(
            "scenario.gguf",
            config=SatyrnConfig(dflash=DFlashMode.ON, drafter_path=Path("drafter.gguf")),
            native=native,
        ).session()


def test_bonsai_sidecar_path_fails_before_generation() -> None:
    native = bonsai_native()

    with pytest.raises(ConfigurationError, match="does not support a DFlash drafter path"):
        satyrn_agent.open(
            "scenario.gguf",
            config=SatyrnConfig(drafter_path=Path("drafter.gguf")),
            native=native,
        ).session()


def test_bonsai_explicit_mtp_on_requires_all_mtp_bindings() -> None:
    native = bonsai_native()
    native.absent.update(_MTP_BINDINGS - {"ds4_engine_model_variant"})

    with pytest.raises(ConfigurationError, match="built-in MTP bindings are missing"):
        satyrn_agent.open("scenario.gguf", config=SatyrnConfig(mtp=MTPMode.ON), native=native).session()


def test_bonsai_auto_without_any_mtp_bindings_stays_plain() -> None:
    native = bonsai_native()
    native.absent.update(_MTP_BINDINGS - {"ds4_engine_model_variant"})
    wrapper = satyrn_agent.open("scenario.gguf", config=SatyrnConfig(), native=native)

    wrapper.session()

    assert isinstance(wrapper.decode_step, PlainStep)


def test_bonsai_auto_with_partial_mtp_bindings_is_rejected() -> None:
    native = bonsai_native()
    native.absent.add("ds4_engine_has_builtin_mtp")

    with pytest.raises(ConfigurationError, match="ambiguous"):
        satyrn_agent.open("scenario.gguf", config=SatyrnConfig(), native=native).session()


def test_device_compute_capability_reports_the_opened_backend_device() -> None:
    native = bonsai_native(backend="cuda")
    wrapper = satyrn_agent.open("scenario.gguf", config=SatyrnConfig(), native=native)
    wrapper.session()

    assert wrapper.device_compute_capability == 86

    native.absent.add("ds4_engine_device_compute_capability")
    wrapper.close()
    assert wrapper.device_compute_capability is None
    other = satyrn_agent.open("scenario.gguf", config=SatyrnConfig(), native=native)
    other.session()
    assert other.device_compute_capability is None
    other.close()


def test_device_compute_capability_is_none_before_the_session_exists() -> None:
    native = bonsai_native(backend="cuda")
    wrapper = satyrn_agent.open("scenario.gguf", config=SatyrnConfig(), native=native)

    assert wrapper.device_compute_capability is None
    assert wrapper.mtp_native_metrics is None


def test_metric_boundaries_fail_closed_when_their_invariants_are_broken() -> None:
    native = bonsai_native()
    wrapper = satyrn_agent.open("scenario.gguf", config=SatyrnConfig(), native=native)
    wrapper.session()
    wrapper._session = None
    with pytest.raises(EngineError, match="initialized session"):
        _ = wrapper.mtp_native_metrics


def test_bonsai_explicit_mtp_on_with_partial_bindings_is_rejected() -> None:
    native = bonsai_native()
    native.absent.add("ds4_session_builtin_mtp_metrics")

    with pytest.raises(ConfigurationError, match="ambiguous"):
        satyrn_agent.open("scenario.gguf", config=SatyrnConfig(mtp=MTPMode.ON), native=native).session()


def test_failed_install_without_mtp_bindings_skips_native_policy_restore() -> None:
    native = bonsai_native()
    native.absent.update(_MTP_BINDINGS - {"ds4_engine_model_variant"})
    native.responses["mode"] = [{"op": "mode", "error": "install failed"}]

    with pytest.raises(DFlashError, match="install failed"):
        satyrn_agent.open("scenario.gguf", config=SatyrnConfig(), native=native).session()

    assert native.mtp_configures == []


@pytest.mark.parametrize(
    ("effort", "expected"),
    [(ReasoningEffort.XHIGH, ThinkMode.HIGH), (ReasoningEffort.MEDIUM, ThinkMode.MEDIUM)],
)
def test_bonsai_reasoning_effort_maps_to_think_mode(effort: ReasoningEffort, expected: ThinkMode) -> None:
    native = bonsai_native()
    wrapper = satyrn_agent.open(
        "scenario.gguf",
        config=SatyrnConfig(reasoning_effort=effort),
        native=native,
        think=ThinkMode.HIGH,
    )

    session = wrapper.session()

    assert session.engine.think == expected


@pytest.mark.parametrize(
    ("effort", "think"),
    [(ReasoningEffort.XHIGH, ThinkMode.MAX), (ReasoningEffort.MEDIUM, ThinkMode.MEDIUM)],
)
def test_matching_reasoning_effort_and_think_mode_are_not_a_conflict(
    effort: ReasoningEffort,
    think: ThinkMode,
) -> None:
    native = bonsai_native()
    wrapper = satyrn_agent.open(
        "scenario.gguf",
        config=SatyrnConfig(reasoning_effort=effort),
        native=native,
        think=think,
    )

    assert (
        resolve_think_mode(
            wrapper._config,
            think=think,
            supports_effort=True,
            model_family=ModelFamily.BONSAI25,
        )
        == think
    )
    wrapper.session()


def test_explicit_reasoning_effort_requires_the_capability_binding() -> None:
    native = bonsai_native()
    native.absent.add("ds4_engine_has_reasoning_effort")

    with pytest.raises(ConfigurationError, match="reasoning effort bindings are missing"):
        satyrn_agent.open(
            "scenario.gguf",
            config=SatyrnConfig(reasoning_effort=ReasoningEffort.MEDIUM),
            native=native,
        ).session()


def test_explicit_reasoning_effort_requires_template_support() -> None:
    native = bonsai_native(effort=False)

    with pytest.raises(ConfigurationError, match="does not support reasoning effort"):
        satyrn_agent.open(
            "scenario.gguf",
            config=SatyrnConfig(reasoning_effort=ReasoningEffort.XHIGH),
            native=native,
        ).session()


def test_explicit_reasoning_effort_rejects_non_thinking() -> None:
    native = bonsai_native()

    with pytest.raises(ConfigurationError, match="requires thinking"):
        satyrn_agent.open(
            "scenario.gguf",
            config=SatyrnConfig(reasoning_effort=ReasoningEffort.XHIGH),
            native=native,
            think=ThinkMode.NONE,
        ).session()


def test_explicit_reasoning_effort_rejects_conflicting_think_mode() -> None:
    native = bonsai_native()

    with pytest.raises(ConfigurationError, match="conflicts"):
        satyrn_agent.open(
            "scenario.gguf",
            config=SatyrnConfig(reasoning_effort=ReasoningEffort.MEDIUM),
            native=native,
            think=ThinkMode.MAX,
        ).session()


def test_qwen_programmatic_medium_remains_valid_without_the_binding() -> None:
    native = ScenarioFakeNative({"script": [10], "calls": []})
    native.absent.add("ds4_engine_has_reasoning_effort")
    wrapper = satyrn_agent.open("scenario.gguf", config=SatyrnConfig(), native=native, think=ThinkMode.MEDIUM)

    session = wrapper.session()

    assert session.engine.think == ThinkMode.MEDIUM


def test_bonsai_non_thinking_requires_all_explicit_sampling_values() -> None:
    native = bonsai_native()

    with pytest.raises(ConfigurationError, match="explicit temperature"):
        satyrn_agent.open("scenario.gguf", config=SatyrnConfig(), native=native, think=ThinkMode.NONE).session()


def test_bonsai_non_thinking_accepts_and_applies_all_four_overrides() -> None:
    native = bonsai_native()
    config = SatyrnConfig(
        sampling=SamplingOverrides(temperature=0.0, top_k=0, top_p=0.0, min_p=0.0),
    )
    wrapper = satyrn_agent.open("scenario.gguf", config=config, native=native, think=ThinkMode.NONE)

    session = wrapper.session()

    policy = session.engine.sampling_defaults
    assert (policy.temperature, policy.top_k, policy.top_p, policy.min_p) == (0.0, 0, 0.0, 0.0)


@pytest.mark.parametrize("enabled", [False, True])
def test_satyrn_open_forwards_embedded_mtp_to_ds4py(monkeypatch: pytest.MonkeyPatch, enabled: bool) -> None:
    native = ScenarioFakeNative({"script": [10], "calls": [], "model_family": "qwen4_35b"})
    captured: dict[str, object] = {}
    original = satyrn_agent.engine.ds4py.open

    def recording_open(model: str | Path, **kwargs: Any) -> object:
        captured.update(kwargs)
        return original(model, **kwargs)

    monkeypatch.setattr(satyrn_agent.engine.ds4py, "open", recording_open)
    wrapper = satyrn_agent.open("scenario.gguf", native=native, embedded_mtp=enabled)
    assert captured["mtp"] is enabled
    wrapper.session()


def test_builtin_mtp_draft_cap_never_reaches_the_dflash_open_options(monkeypatch: pytest.MonkeyPatch) -> None:
    native = native_for_dflash("alpha beta")
    captured: dict[str, object] = {}
    original = satyrn_agent.engine.ds4py.open

    def recording_open(model: str | Path, **kwargs: Any) -> object:
        captured.update(kwargs)
        return original(model, **kwargs)

    monkeypatch.setattr(satyrn_agent.engine.ds4py, "open", recording_open)
    wrapper = satyrn_agent.open(
        "scenario.gguf",
        config=SatyrnConfig(
            dflash=DFlashMode.ON,
            drafter_path=Path("drafter.gguf"),
            draft_tokens=2,
            builtin_mtp_draft_tokens=7,
        ),
        native=native,
    )

    wrapper.session()

    assert captured["mtp_path"] == Path("drafter.gguf")
    assert captured["mtp_draft_tokens"] == 2
    assert "builtin_mtp_draft_tokens" not in captured


def test_bonsai_defaults_to_high_when_no_effort_is_configured() -> None:
    native = bonsai_native()

    session = satyrn_agent.open("scenario.gguf", config=SatyrnConfig(), native=native, think=ThinkMode.HIGH).session()

    assert session.engine.think == ThinkMode.HIGH


def test_bonsai_runtime_dflash_on_is_rejected_without_mutating_state() -> None:
    native = bonsai_native()
    wrapper = satyrn_agent.open("scenario.gguf", config=SatyrnConfig(), native=native)
    wrapper.session()
    previous = wrapper.decode_step

    with pytest.raises(DFlashUnavailable, match="does not support DFlash"):
        wrapper.controller.set_dflash("on")

    assert wrapper.decode_step is previous


def test_builtin_mtp_requires_two_verify_rows() -> None:
    native = bonsai_native()
    native.config["mtp_verify_rows"] = 1

    with pytest.raises(ConfigurationError, match="at least two verify rows"):
        satyrn_agent.open("scenario.gguf", config=SatyrnConfig(), native=native).session()


def test_native_mtp_configuration_failure_uses_mtp_error() -> None:
    native = bonsai_native()
    native.responses["configure_mtp"] = [{"op": "configure_mtp", "error": "configure failed"}]

    with pytest.raises(MTPError, match="configure failed"):
        satyrn_agent.open("scenario.gguf", config=SatyrnConfig(), native=native).session()


def test_negative_native_verify_rows_is_an_mtp_error() -> None:
    native = bonsai_native()
    native.responses["mtp_verify_rows"] = [{"op": "mtp_verify_rows", "value": -1}]

    with pytest.raises(DFlashError, match="negative row count"):
        satyrn_agent.open("scenario.gguf", config=SatyrnConfig(), native=native).session()


def test_native_mtp_metrics_are_exposed_separately_from_host_metrics() -> None:
    native = bonsai_native()
    native.responses["mtp_metrics"] = [
        {
            "op": "mtp_metrics",
            "metrics": {
                "committed_blocks": 4,
                "drafts_offered": 7,
                "drafts_accepted": 5,
                "discarded_tails": 2,
            },
        }
    ]
    wrapper = satyrn_agent.open("scenario.gguf", config=SatyrnConfig(), native=native)

    wrapper.session()

    metrics = wrapper.mtp_native_metrics
    assert metrics is not None
    assert metrics.committed_blocks == 4
    assert metrics.drafts_offered == 7
    assert metrics.drafts_accepted == 5
    assert metrics.discarded_tails == 2
    assert wrapper.mtp_metrics == MTPMetrics()


def test_native_mtp_metrics_are_absent_after_close() -> None:
    native = bonsai_native()
    wrapper = satyrn_agent.open("scenario.gguf", config=SatyrnConfig(), native=native)
    wrapper.session()

    wrapper.close()

    assert wrapper.mtp_native_metrics is None


def test_native_mtp_metrics_are_absent_for_a_plain_qwen_session() -> None:
    wrapper = satyrn_agent.open(
        "scenario.gguf", config=SatyrnConfig(), native=ScenarioFakeNative({"script": [10], "calls": []})
    )

    wrapper.session()

    assert wrapper.mtp_native_metrics is None


def test_mtp_binding_set_is_split_from_dflash_bindings() -> None:
    native = ScenarioFakeNative(
        {
            "script": [10],
            "calls": [],
            "missing": {
                "ds4_engine_model_variant",
                "ds4_engine_has_reasoning_effort",
                "ds4_engine_has_builtin_mtp",
                "ds4_engine_builtin_mtp_verify_rows",
                "ds4_session_builtin_mtp_configure",
                "ds4_session_builtin_mtp_draft",
                "ds4_session_builtin_mtp_verify",
                "ds4_session_builtin_mtp_verify_select",
                "ds4_session_builtin_mtp_verify_commit",
                "ds4_session_builtin_mtp_metrics",
            },
        }
    )
    adapter = CtypesDFlashNative(native)

    assert adapter.missing_dflash == ()
    assert set(adapter.missing_mtp) == {
        "ds4_engine_has_builtin_mtp",
        "ds4_engine_builtin_mtp_verify_rows",
        "ds4_session_builtin_mtp_configure",
        "ds4_session_builtin_mtp_draft",
        "ds4_session_builtin_mtp_verify",
        "ds4_session_builtin_mtp_verify_select",
        "ds4_session_builtin_mtp_verify_commit",
        "ds4_session_builtin_mtp_metrics",
    }
    assert adapter.missing_reasoning_effort == ("ds4_engine_has_reasoning_effort",)
    assert adapter.model_variant(0) is None


def test_qwen_explicit_effort_requires_the_capability_binding() -> None:
    native = ScenarioFakeNative({"script": [10], "calls": [], "has_reasoning_effort": False})

    with pytest.raises(ConfigurationError, match="does not support reasoning effort"):
        satyrn_agent.open(
            "scenario.gguf",
            config=SatyrnConfig(reasoning_effort=ReasoningEffort.XHIGH),
            native=native,
        ).session()


@pytest.mark.parametrize(("numerics", "mode"), [(PrefillNumerics.ROUNDED, 1), (PrefillNumerics.COMPENSATED, 0)])
def test_prefill_numerics_is_applied_before_the_session_is_returned(numerics: PrefillNumerics, mode: int) -> None:
    native = bonsai_native()
    wrapper = satyrn_agent.open("scenario.gguf", config=SatyrnConfig(prefill_numerics=numerics), native=native)
    assert native.mpp_rounded_calls == []

    wrapper.session()

    assert native.mpp_rounded_calls == [mode]
    wrapper.close()


def test_unset_prefill_numerics_restores_the_native_default() -> None:
    native = bonsai_native()
    wrapper = satyrn_agent.open("scenario.gguf", config=SatyrnConfig(), native=native)

    wrapper.session()

    assert native.mpp_rounded_calls == [-1]
    wrapper.close()


def test_unset_prefill_numerics_tolerates_the_missing_setter() -> None:
    native = bonsai_native()
    native.absent.add("ds4_engine_set_bonsai25_mpp_rounded")
    wrapper = satyrn_agent.open("scenario.gguf", config=SatyrnConfig(), native=native)

    wrapper.session()

    assert native.mpp_rounded_calls == []
    wrapper.close()


def test_unset_prefill_numerics_ignores_an_unsupported_backend() -> None:
    native = bonsai_native(backend="cuda")
    native.mpp_rounded_refused = True
    wrapper = satyrn_agent.open("scenario.gguf", config=SatyrnConfig(), native=native)

    wrapper.session()

    assert native.mpp_rounded_calls == [-1]
    wrapper.close()


def test_unset_prefill_numerics_after_rounded_restores_the_default() -> None:
    native = bonsai_native()
    first = satyrn_agent.open(
        "scenario.gguf", config=SatyrnConfig(prefill_numerics=PrefillNumerics.ROUNDED), native=native
    )
    first.session()
    second = satyrn_agent.open("scenario.gguf", config=SatyrnConfig(), native=native)
    second.session()

    assert native.mpp_rounded_calls == [1, -1]
    assert native.mpp_rounded_override is None
    first.close()
    second.close()


def test_prefill_numerics_requires_the_native_setter() -> None:
    native = bonsai_native()
    native.absent.add("ds4_engine_set_bonsai25_mpp_rounded")
    wrapper = satyrn_agent.open(
        "scenario.gguf", config=SatyrnConfig(prefill_numerics=PrefillNumerics.ROUNDED), native=native
    )

    with pytest.raises(ConfigurationError, match="prefill_numerics requires ds4_engine_set_bonsai25_mpp_rounded"):
        wrapper.session()


def test_prefill_numerics_fails_when_the_engine_refuses_it() -> None:
    native = bonsai_native(backend="cuda")
    native.mpp_rounded_refused = True
    wrapper = satyrn_agent.open(
        "scenario.gguf", config=SatyrnConfig(prefill_numerics=PrefillNumerics.ROUNDED), native=native
    )

    with pytest.raises(ConfigurationError, match=r"Bonsai 2\.5 on Metal"):
        wrapper.session()
    assert native.mpp_rounded_calls == [1]
