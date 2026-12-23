import json
from pathlib import Path
from types import MappingProxyType
from typing import cast

import pytest
from ds4py import ThinkMode
from jsonschema import Draft202012Validator

import satyrn_agent
from satyrn_agent import config_from_dict
from satyrn_agent._native import DFlashPolicyNative
from satyrn_agent.config import (
    DFlashMode,
    ModelFamily,
    MTPMode,
    PrefillNumerics,
    ReasoningEffort,
    SamplingOverrides,
    SatyrnConfig,
    ThinkBudgetConfig,
    ThinkCloseMode,
)
from satyrn_agent.controller import RuntimeController, RuntimeState
from satyrn_agent.errors import ConfigurationError
from satyrn_agent.mtp import ResolvedMTPPolicy, resolve_mtp_policy, resolve_think_mode
from tests.e2e.model_free._runner import run_scenario
from tests.e2e.model_free._schema import CONFIG_SCHEMA_PATH
from tests.e2e.scenarios._generated.scenario_types import Scenario


@pytest.mark.parametrize("value", ["soft", "", None, 1])
def test_think_budget_rejects_invalid_close(value: object) -> None:
    with pytest.raises((TypeError, ValueError), match="close"):
        ThinkBudgetConfig(max_tokens=10, bias=1.0, close=cast("ThinkCloseMode", value))


@pytest.mark.parametrize("value", [1, 0, "true", None])
def test_think_budget_rejects_non_boolean_first_write(value: object) -> None:
    with pytest.raises(TypeError, match="until_first_write"):
        ThinkBudgetConfig(max_tokens=10, bias=1.0, until_first_write=cast("bool", value))


def test_external_defaults_convert_to_domain_config() -> None:
    assert config_from_dict({}) == SatyrnConfig()


def test_external_partial_sampling_keeps_missing_top_k() -> None:
    config = config_from_dict({"sampling": {"temperature": 0.5}})

    assert config.sampling.temperature == 0.5
    assert config.sampling.top_k is None


def test_external_full_config_converts_modes_paths_and_values() -> None:
    config = config_from_dict(
        {
            "dflash": "on",
            "drafter_path": "drafter.gguf",
            "draft_tokens": 7,
            "sampling": {"temperature": 0.0, "top_k": 0, "top_p": 0.0, "min_p": 0.0},
            "think_budget": {"max_tokens": 20, "bias": 2.5, "close": "force", "until_first_write": True},
        }
    )

    assert config == SatyrnConfig(
        dflash=DFlashMode.ON,
        drafter_path=Path("drafter.gguf"),
        draft_tokens=7,
        sampling=SamplingOverrides(temperature=0.0, top_k=0, top_p=0.0, min_p=0.0),
        think_budget=ThinkBudgetConfig(
            max_tokens=20,
            bias=2.5,
            close=ThinkCloseMode.FORCE,
            until_first_write=True,
        ),
    )


@pytest.mark.parametrize(
    ("document", "error", "match"),
    [
        ([], TypeError, "object"),
        ({"unknown": 1}, ConfigurationError, "unknown"),
        ({"dflash": True}, TypeError, "dflash"),
        ({"dflash": "bogus"}, ConfigurationError, "dflash"),
        ({"drafter_path": 1}, TypeError, "drafter_path"),
        ({"draft_tokens": True}, TypeError, "draft_tokens"),
        ({"draft_tokens": -1}, ConfigurationError, "draft_tokens"),
        ({"sampling": None}, TypeError, "sampling"),
        ({"sampling": {"unknown": 1}}, ConfigurationError, "unknown sampling"),
        ({"sampling": {"temperature": -1}}, ConfigurationError, "non-negative"),
        ({"think_budget": []}, TypeError, "think_budget"),
        ({"think_budget": {}}, ConfigurationError, "max_tokens"),
        ({"think_budget": {"max_tokens": 1, "bias": 1, "unknown": 1}}, ConfigurationError, "unknown think_budget"),
        ({"think_budget": {"max_tokens": 1, "bias": 1, "close": "soft"}}, ConfigurationError, "close"),
        ({"think_budget": {"max_tokens": 1, "bias": 1, "close": 1}}, TypeError, "close"),
        ({"think_budget": {"max_tokens": 1, "bias": 1, "until_first_write": 1}}, TypeError, "until_first_write"),
        ({"sampling": {"temperature": None}}, TypeError, "temperature"),
        ({"sampling": {"top_k": True}}, TypeError, "top_k"),
        ({"sampling": {"temperature": float("nan")}}, ConfigurationError, "finite"),
        ({"sampling": {"top_p": 1.1}}, ConfigurationError, "top_p"),
        ({"sampling": {"min_p": -0.1}}, ConfigurationError, "min_p"),
        ({"think_budget": {"max_tokens": True, "bias": 1}}, TypeError, "max_tokens"),
        ({"think_budget": {"max_tokens": 0, "bias": 1}}, ConfigurationError, "max_tokens"),
        ({"think_budget": {"max_tokens": 1, "bias": 0}}, ConfigurationError, "bias"),
        ({"think_budget": {"max_tokens": 1, "bias": float("inf")}}, ConfigurationError, "bias"),
        ({"dflash": "on"}, ConfigurationError, "drafter_path"),
        ({"dflash": "on", "drafter_path": ""}, ConfigurationError, "non-empty"),
        ({"drafter_path": ""}, ConfigurationError, "drafter_path must be non-empty"),
        ({"drafter_path": "   "}, ConfigurationError, "drafter_path must be non-empty"),
        ({"sampling": {"temperature": True}}, TypeError, "temperature"),
        ({"sampling": {"temperature": 10**1000}}, ConfigurationError, "finite"),
        ({"draft_tokens": 1.5}, TypeError, "draft_tokens"),
        ({"sampling": {"top_k": 1.0}}, TypeError, "top_k"),
        ({1: "x"}, TypeError, "object"),
        ({"dflash": "on", "drafter_path": None}, ConfigurationError, "drafter_path"),
    ],
)
def test_external_config_rejects_invalid_values(
    document: object,
    error: type[Exception],
    match: str,
) -> None:
    with pytest.raises(error, match=match):
        config_from_dict(document)


def test_external_config_accepts_read_only_mappings() -> None:
    config = config_from_dict(MappingProxyType({"dflash": "off"}))

    assert config.dflash is DFlashMode.OFF


def test_invalid_external_config_never_opens_native(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden_open(*args: object, **kwargs: object) -> None:
        raise AssertionError("native open must not be called")

    monkeypatch.setattr(satyrn_agent, "open", forbidden_open)
    scenario = Scenario(
        version=1,
        id="invalid-external-config",
        backend="metal",
        native={"script": [], "calls": []},
        config={"dflash": "on", "drafter_path": ""},
        rounds=[],
        expected_branches={"policy-error"},
    )

    result = run_scenario(scenario)

    assert isinstance(result.rounds[0].error, ConfigurationError)


# --- MTP and reasoning-effort configuration -----------------------------------


def test_mtp_defaults_preserve_existing_behavior() -> None:
    config = SatyrnConfig()

    assert config.mtp is MTPMode.AUTO
    assert config.builtin_mtp_draft_tokens == 0
    assert config.mtp_p_min is None
    assert config.reasoning_effort is None


def test_schema_nullable_reasoning_effort_round_trips_to_the_parser() -> None:
    document = {"reasoning_effort": None, "mtp_p_min": None}
    Draft202012Validator(json.loads(CONFIG_SCHEMA_PATH.read_text())).validate(document)

    config = config_from_dict(document)

    assert config.reasoning_effort is None
    assert config.mtp_p_min is None


def test_external_mtp_values_convert_to_domain_config() -> None:
    config = config_from_dict(
        {
            "mtp": "on",
            "builtin_mtp_draft_tokens": 3,
            "mtp_p_min": 0.0,
            "reasoning_effort": "medium",
        }
    )

    assert config.mtp is MTPMode.ON
    assert config.builtin_mtp_draft_tokens == 3
    assert config.mtp_p_min == 0.0
    assert config.reasoning_effort is ReasoningEffort.MEDIUM


@pytest.mark.parametrize(
    ("document", "error", "match"),
    [
        ({"mtp": True}, TypeError, "mtp"),
        ({"mtp": "bogus"}, ConfigurationError, "mtp"),
        ({"builtin_mtp_draft_tokens": True}, TypeError, "builtin_mtp_draft_tokens"),
        ({"builtin_mtp_draft_tokens": 1.5}, TypeError, "builtin_mtp_draft_tokens"),
        ({"builtin_mtp_draft_tokens": -1}, ConfigurationError, "builtin_mtp_draft_tokens"),
        ({"mtp_p_min": True}, TypeError, "mtp_p_min"),
        ({"mtp_p_min": "0.5"}, TypeError, "mtp_p_min"),
        ({"mtp_p_min": -0.1}, ConfigurationError, "mtp_p_min"),
        ({"mtp_p_min": 1.1}, ConfigurationError, "mtp_p_min"),
        ({"mtp_p_min": float("nan")}, ConfigurationError, "finite"),
        ({"mtp_p_min": float("inf")}, ConfigurationError, "finite"),
        ({"reasoning_effort": True}, TypeError, "reasoning_effort"),
        ({"reasoning_effort": "low"}, ConfigurationError, "reasoning_effort"),
        ({"reasoning_effort": "high"}, ConfigurationError, "reasoning_effort"),
        ({"dflash": "on", "drafter_path": "drafter.gguf", "mtp": "on"}, ConfigurationError, "both"),
        ({"mtp": "on", "drafter_path": "drafter.gguf"}, ConfigurationError, "drafter_path"),
    ],
)
def test_external_config_rejects_invalid_mtp_values(
    document: object,
    error: type[Exception],
    match: str,
) -> None:
    with pytest.raises(error, match=match):
        config_from_dict(document)


@pytest.mark.parametrize("value", ["auto", 1, True, None])
def test_domain_config_rejects_raw_mtp_modes(value: object) -> None:
    with pytest.raises((TypeError, ValueError), match="mtp"):
        SatyrnConfig(mtp=cast("MTPMode", value))


@pytest.mark.parametrize("value", [1, "xhigh", True])
def test_domain_config_rejects_raw_reasoning_effort(value: object) -> None:
    with pytest.raises((TypeError, ValueError), match="reasoning_effort"):
        SatyrnConfig(reasoning_effort=cast("ReasoningEffort", value))


def test_model_family_maps_known_native_variants_only() -> None:
    assert ModelFamily.from_variant(7) is ModelFamily.QWEN4_35B
    assert ModelFamily.from_variant(8) is ModelFamily.QWEN35
    assert ModelFamily.from_variant(9) is ModelFamily.BONSAI25
    assert ModelFamily.from_variant(10) is ModelFamily.BONSAI2_9B
    with pytest.raises(ConfigurationError, match="unknown native model variant 99"):
        ModelFamily.from_variant(99)


def test_qwen4_reasoning_effort_uses_upstream_max_for_xhigh() -> None:
    config = SatyrnConfig(reasoning_effort=ReasoningEffort.XHIGH)
    assert (
        resolve_think_mode(
            config,
            think=ThinkMode.HIGH,
            supports_effort=True,
            model_family=ModelFamily.QWEN4_35B,
        )
        == ThinkMode.MAX
    )
    config = SatyrnConfig(reasoning_effort=ReasoningEffort.MEDIUM)
    assert (
        resolve_think_mode(
            config,
            think=ThinkMode.HIGH,
            supports_effort=True,
            model_family=ModelFamily.QWEN4_35B,
        )
        == ThinkMode.MEDIUM
    )
    config = SatyrnConfig(reasoning_effort=ReasoningEffort.XHIGH)
    assert (
        resolve_think_mode(
            config,
            think=ThinkMode.HIGH,
            supports_effort=True,
            model_family=ModelFamily.QWEN35,
        )
        == ThinkMode.HIGH
    )


def test_controller_rejects_unknown_model_family() -> None:
    controller = RuntimeController.__new__(RuntimeController)
    controller._family = cast("ModelFamily", json.loads('"future-family"'))
    controller._config = SatyrnConfig()
    controller._backend = "metal"
    controller._native = cast("DFlashPolicyNative", object())

    with pytest.raises(ConfigurationError, match="unsupported model family future-family"):
        controller._select(
            0,
            0,
            DFlashMode.OFF,
            MTPMode.OFF,
            cast("RuntimeState", object()),
        )


def _policy(
    config: SatyrnConfig,
    *,
    backend: str = "metal",
    family: ModelFamily = ModelFamily.BONSAI25,
    has_head: bool = True,
) -> ResolvedMTPPolicy:
    return resolve_mtp_policy(config, backend=backend, model_family=family, has_builtin_mtp=has_head)


@pytest.mark.parametrize(
    ("backend", "draft_tokens", "p_min"),
    [("metal", 1, 0.6), ("cuda", 3, 0.1)],
)
def test_bonsai_auto_resolves_backend_defaults(backend: str, draft_tokens: int, p_min: float) -> None:
    policy = _policy(SatyrnConfig(), backend=backend)

    assert policy == ResolvedMTPPolicy(MTPMode.ON, draft_tokens, p_min)


def test_bonsai_explicit_caps_and_probability_win() -> None:
    policy = _policy(SatyrnConfig(builtin_mtp_draft_tokens=2, mtp_p_min=0.0), backend="cuda")

    assert policy == ResolvedMTPPolicy(MTPMode.ON, 2, 0.0)


def test_bonsai_auto_without_a_head_resolves_off() -> None:
    assert _policy(SatyrnConfig(), has_head=False) == ResolvedMTPPolicy(MTPMode.OFF, 0, None)


def test_bonsai_explicit_on_without_a_head_fails() -> None:
    with pytest.raises(ConfigurationError, match="requires a loaded MTP head"):
        _policy(SatyrnConfig(mtp=MTPMode.ON), has_head=False)


def test_bonsai_off_with_a_head_resolves_off() -> None:
    assert _policy(SatyrnConfig(mtp=MTPMode.OFF)) == ResolvedMTPPolicy(MTPMode.OFF, 0, None)


def test_bonsai_auto_on_an_unsupported_backend_resolves_off() -> None:
    assert _policy(SatyrnConfig(), backend="cpu") == ResolvedMTPPolicy(MTPMode.OFF, 0, None)


def test_bonsai_explicit_on_requires_metal_or_cuda() -> None:
    with pytest.raises(ConfigurationError, match="requires Metal or CUDA"):
        _policy(SatyrnConfig(mtp=MTPMode.ON), backend="cpu")


def test_bonsai_explicit_on_requires_metal_or_cuda_even_without_a_head() -> None:
    with pytest.raises(ConfigurationError, match="requires a loaded MTP head"):
        _policy(SatyrnConfig(mtp=MTPMode.ON), backend="cpu", has_head=False)


@pytest.mark.parametrize("has_head", [True, False])
def test_bonsai_rejects_dflash_on_with_and_without_a_head(has_head: bool) -> None:
    config = SatyrnConfig(dflash=DFlashMode.ON, drafter_path=Path("drafter.gguf"))

    with pytest.raises(ConfigurationError, match="does not support DFlash"):
        _policy(config, has_head=has_head)


@pytest.mark.parametrize("has_head", [True, False])
def test_bonsai_rejects_a_sidecar_path_with_and_without_a_head(has_head: bool) -> None:
    config = SatyrnConfig(drafter_path=Path("drafter.gguf"))

    with pytest.raises(ConfigurationError, match="does not support a DFlash drafter path"):
        _policy(config, has_head=has_head)


@pytest.mark.parametrize("has_head", [True, False])
def test_qwen_rejects_explicit_mtp_on_with_and_without_a_head(has_head: bool) -> None:
    with pytest.raises(ConfigurationError, match="not supported for Qwen"):
        _policy(SatyrnConfig(mtp=MTPMode.ON), family=ModelFamily.QWEN35, has_head=has_head)


@pytest.mark.parametrize("mode", [MTPMode.AUTO, MTPMode.OFF])
def test_qwen_mtp_never_engages(mode: MTPMode) -> None:
    config = SatyrnConfig(mtp=mode)

    assert _policy(config, family=ModelFamily.QWEN35) == ResolvedMTPPolicy(MTPMode.OFF, 0, None)


def test_qwen4_mtp_policy_is_explicitly_off_or_rejected() -> None:
    for mode in (MTPMode.AUTO, MTPMode.OFF):
        assert _policy(SatyrnConfig(mtp=mode), family=ModelFamily.QWEN4_35B) == ResolvedMTPPolicy(MTPMode.OFF, 0, None)
    with pytest.raises(ConfigurationError, match="not supported for Qwen"):
        _policy(SatyrnConfig(mtp=MTPMode.ON), family=ModelFamily.QWEN4_35B)


def test_both_explicit_draft_systems_are_invalid_at_construction() -> None:
    with pytest.raises(ConfigurationError, match="both be on"):
        SatyrnConfig(dflash=DFlashMode.ON, drafter_path=Path("drafter.gguf"), mtp=MTPMode.ON)


@pytest.mark.parametrize("mode", [MTPMode.AUTO, MTPMode.OFF])
def test_bonsai2_9b_mtp_never_engages(mode: MTPMode) -> None:
    assert _policy(SatyrnConfig(mtp=mode), family=ModelFamily.BONSAI2_9B) == ResolvedMTPPolicy(MTPMode.OFF, 0, None)


@pytest.mark.parametrize("has_head", [True, False])
def test_bonsai2_9b_rejects_explicit_mtp_on(has_head: bool) -> None:
    with pytest.raises(ConfigurationError, match="Bonsai 2 9B does not support built-in MTP"):
        _policy(SatyrnConfig(mtp=MTPMode.ON), family=ModelFamily.BONSAI2_9B, has_head=has_head)


@pytest.mark.parametrize("has_head", [True, False])
def test_bonsai2_9b_rejects_dflash_on(has_head: bool) -> None:
    config = SatyrnConfig(dflash=DFlashMode.ON, drafter_path=Path("drafter.gguf"))

    with pytest.raises(ConfigurationError, match="Bonsai 2 9B does not support DFlash"):
        _policy(config, family=ModelFamily.BONSAI2_9B, has_head=has_head)


@pytest.mark.parametrize("has_head", [True, False])
def test_bonsai2_9b_rejects_a_sidecar_path(has_head: bool) -> None:
    config = SatyrnConfig(drafter_path=Path("drafter.gguf"))

    with pytest.raises(ConfigurationError, match="Bonsai 2 9B does not support a DFlash drafter path"):
        _policy(config, family=ModelFamily.BONSAI2_9B, has_head=has_head)


# --- Bonsai prefill numerics --------------------------------------------------


def test_prefill_numerics_defaults_to_the_native_default() -> None:
    assert SatyrnConfig().prefill_numerics is None
    assert config_from_dict({}).prefill_numerics is None


@pytest.mark.parametrize(
    ("value", "expected"),
    [("rounded", PrefillNumerics.ROUNDED), ("compensated", PrefillNumerics.COMPENSATED), (None, None)],
)
def test_external_prefill_numerics_round_trips_through_the_schema(
    value: str | None,
    expected: PrefillNumerics | None,
) -> None:
    document = {"prefill_numerics": value}
    Draft202012Validator(json.loads(CONFIG_SCHEMA_PATH.read_text())).validate(document)

    assert config_from_dict(document).prefill_numerics is expected


@pytest.mark.parametrize(
    ("value", "error"),
    [(True, TypeError), (1, TypeError), ("fast", ConfigurationError), ("ROUNDED", ConfigurationError)],
)
def test_external_config_rejects_invalid_prefill_numerics(value: object, error: type[Exception]) -> None:
    with pytest.raises(error, match="prefill_numerics"):
        config_from_dict({"prefill_numerics": value})


@pytest.mark.parametrize("value", ["rounded", 1, True])
def test_domain_config_rejects_raw_prefill_numerics(value: object) -> None:
    with pytest.raises((TypeError, ValueError), match="prefill_numerics"):
        SatyrnConfig(prefill_numerics=cast("PrefillNumerics", value))
