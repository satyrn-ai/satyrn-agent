import json
from pathlib import Path
from typing import Any

import pytest

from tests.e2e.model_free._schema import iter_scenarios, load_scenario, load_scenarios

SCHEMA_ROOT = Path(__file__).parents[1]


def valid_document() -> dict[str, Any]:
    return {
        "version": 1,
        "id": "basic",
        "backend": "metal",
        "native": {
            "script": [11, 12],
            "calls": [{"op": "draft", "tokens": [12]}],
            "sampling_defaults": {"temperature": 0.6, "top_k": 20, "top_p": 0.95, "min_p": 0.0},
        },
        "config": {"dflash": "auto", "drafter_path": "drafter.gguf"},
        "rounds": [
            {
                "prompt": "Say hello.",
                "max_tokens": 2,
                "expect": {
                    "reason": "max_tokens",
                    "token_ids": [11, 12],
                    "native_position": 2,
                    "rng": 1,
                    "metrics": {
                        "committed_blocks": 1,
                        "drafts_offered": 1,
                        "drafts_accepted": 1,
                        "replacement_anchors": 0,
                        "discarded_tails": 0,
                    },
                    "metadata": [],
                    "event_types": ["Token", "Token", "Stopped"],
                },
            }
        ],
        "expected_branches": ["anchor"],
    }


def write_document(path: Path, document: dict[str, Any]) -> Path:
    path.write_text(json.dumps(document))
    return path


def test_load_valid_scenario_uses_generated_types() -> None:
    scenario = load_scenario(SCHEMA_ROOT / "scenarios" / "basic_round.json")

    assert scenario["id"] == "basic-round"
    assert scenario["native"]["calls"][0]["op"] == "draft"
    assert scenario["rounds"][0]["expect"]["token_ids"] == [11, 12]


def test_iter_scenarios_loads_documents_in_name_order() -> None:
    scenarios = list(iter_scenarios())

    assert [scenario["id"] for scenario in scenarios] == sorted(scenario["id"] for scenario in scenarios)


def test_missing_id_is_rejected(tmp_path: Path) -> None:
    document = valid_document()
    del document["id"]
    path = write_document(tmp_path / "missing.json", document)

    with pytest.raises(ValueError, match="id"):
        load_scenario(path)


def test_boolean_is_not_an_integer(tmp_path: Path) -> None:
    document = valid_document()
    document["rounds"][0]["max_tokens"] = True

    with pytest.raises(ValueError, match="max_tokens"):
        load_scenario(write_document(tmp_path / "boolean.json", document))


def test_unknown_native_operation_is_rejected(tmp_path: Path) -> None:
    document = valid_document()
    document["native"]["calls"][0]["op"] = "unknown"

    with pytest.raises(ValueError, match="op"):
        load_scenario(write_document(tmp_path / "operation.json", document))


def test_invalid_nested_call_is_rejected(tmp_path: Path) -> None:
    document = valid_document()
    document["native"]["calls"][0]["tokens"] = "12"

    with pytest.raises(ValueError, match="tokens"):
        load_scenario(write_document(tmp_path / "nested.json", document))


def test_version_rejects_boolean(tmp_path: Path) -> None:
    document = valid_document()
    document["version"] = True

    with pytest.raises(ValueError, match="scenario does not match"):
        load_scenario(write_document(tmp_path / "version.json", document))


def test_explicit_null_sampling_override_is_rejected(tmp_path: Path) -> None:
    document = valid_document()
    document["config"]["sampling"] = {"temperature": None}

    with pytest.raises(ValueError, match="scenario does not match"):
        load_scenario(write_document(tmp_path / "null-sampling.json", document))


@pytest.mark.parametrize(("name", "value"), [("temperature", -1), ("top_p", 1.1), ("min_p", -0.1), ("top_k", -1)])
def test_sampling_ranges_are_rejected(tmp_path: Path, name: str, value: float) -> None:
    document = valid_document()
    document["config"]["sampling"] = {name: value}

    with pytest.raises(ValueError, match="scenario does not match"):
        load_scenario(write_document(tmp_path / f"{name}.json", document))


def test_unhashable_operation_is_a_validation_error(tmp_path: Path) -> None:
    document = valid_document()
    document["native"]["calls"][0]["op"] = []

    with pytest.raises(ValueError, match="op"):
        load_scenario(write_document(tmp_path / "unhashable.json", document))


@pytest.mark.parametrize("field", ["expected_branches", "stop_tokens", "missing"])
def test_collection_constraints_are_enforced(tmp_path: Path, field: str) -> None:
    document = valid_document()
    if field == "expected_branches":
        document[field] = []
    else:
        document["native"][field] = [1, 1]

    with pytest.raises(ValueError, match="scenario does not match"):
        load_scenario(write_document(tmp_path / f"{field}.json", document))


@pytest.mark.parametrize("drafter_path", ["", "   "])
def test_empty_drafter_is_rejected_by_scenario_schema(tmp_path: Path, drafter_path: str) -> None:
    document = valid_document()
    document["config"] = {"dflash": "auto", "drafter_path": drafter_path}

    with pytest.raises(ValueError, match="scenario does not match"):
        load_scenario(write_document(tmp_path / "empty-drafter.json", document))


def test_on_without_drafter_is_rejected_by_scenario_schema(tmp_path: Path) -> None:
    document = valid_document()
    document["config"] = {"dflash": "on"}

    with pytest.raises(ValueError, match="scenario does not match"):
        load_scenario(write_document(tmp_path / "on-without-drafter.json", document))


def test_duplicate_scenario_ids_are_rejected(tmp_path: Path) -> None:
    first = write_document(tmp_path / "first.json", valid_document())
    second = write_document(tmp_path / "second.json", valid_document())

    with pytest.raises(ValueError, match="duplicate"):
        load_scenarios([first, second])


# --- Built-in MTP scenario schema ---------------------------------------------


def test_loaded_builtin_mtp_scenario_uses_generated_types() -> None:
    scenario = load_scenario(SCHEMA_ROOT / "scenarios" / "mtp-full-acceptance.json")

    assert scenario["native"]["model_family"] == "bonsai25"
    assert scenario["native"]["has_builtin_mtp"] is True
    assert scenario["native"]["mtp_verify_rows"] == 2
    assert scenario["rounds"][0]["expect"]["mtp_metrics"]["drafts_accepted"] == 2


def test_cuda_backend_is_supported_for_mtp_scenarios(tmp_path: Path) -> None:
    document = valid_document()
    document["backend"] = "cuda"

    assert load_scenario(write_document(tmp_path / "cuda.json", document))["backend"] == "cuda"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("model_family", "unknown"),
        ("has_builtin_mtp", "yes"),
        ("mtp_verify_rows", -1),
        ("has_reasoning_effort", 1),
    ],
)
def test_invalid_mtp_native_settings_are_rejected(tmp_path: Path, field: str, value: object) -> None:
    document = valid_document()
    document["native"][field] = value

    with pytest.raises(ValueError, match="scenario does not match"):
        load_scenario(write_document(tmp_path / f"{field}.json", document))


@pytest.mark.parametrize(
    "call",
    [
        {"op": "configure_mtp", "mode": 3},
        {"op": "configure_mtp", "draft_tokens": -1},
        {"op": "configure_mtp", "p_min": 1.1},
        {"op": "mtp_metrics", "metrics": {"committed_blocks": 1}},
        {"op": "model_family", "family": "unknown"},
    ],
)
def test_invalid_mtp_native_calls_are_rejected(tmp_path: Path, call: dict[str, object]) -> None:
    document = valid_document()
    document["native"]["calls"].append(call)

    with pytest.raises(ValueError, match="scenario does not match"):
        load_scenario(write_document(tmp_path / "mtp-call.json", document))


@pytest.mark.parametrize("value", ["bogus", 1])
def test_invalid_mtp_config_is_rejected_by_the_config_schema(tmp_path: Path, value: object) -> None:
    document = valid_document()
    document["config"]["mtp"] = value

    with pytest.raises(ValueError, match="scenario does not match"):
        load_scenario(write_document(tmp_path / "mtp-config.json", document))


def test_mtp_on_with_dflash_on_is_rejected_by_the_config_schema(tmp_path: Path) -> None:
    document = valid_document()
    document["config"] = {
        "dflash": "on",
        "drafter_path": "drafter.gguf",
        "mtp": "on",
    }

    with pytest.raises(ValueError, match="scenario does not match"):
        load_scenario(write_document(tmp_path / "both-drafters.json", document))
