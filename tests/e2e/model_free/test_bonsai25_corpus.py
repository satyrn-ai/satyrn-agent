"""Contract and malformed-input coverage for the pinned Bonsai 2.5 reference."""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping
from typing import cast

import jinja2
import pytest
from ds4py._json import is_string_key_mapping

from tests.e2e.bonsai25 import corpus as bonsai
from tests.e2e.bonsai25 import reference as bonsai_reference
from tests.e2e.corpus import is_corpus

_PROMPTS = ("ordinary", "xhigh", "medium", "native-tool", "multi-turn")


def _sampling() -> dict[str, object]:
    return {"temperature": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.0}


def _target(path_env: str, sha256: str, quantization: str) -> dict[str, object]:
    return {
        "architecture": "bonsai25",
        "path_env": path_env,
        "sha256": sha256,
        "quantization": quantization,
        "sampling_defaults": _sampling(),
    }


def _mapping(parent: Mapping[str, object], key: str) -> dict[str, object]:
    value = parent[key]
    assert is_string_key_mapping(value)
    return dict(value)


def _prompt(document: dict[str, object]) -> dict[str, object]:
    prompts = cast("list[object]", document["prompts"])
    assert is_string_key_mapping(prompts[0])
    return dict(prompts[0])


def _run(prompt: dict[str, object], index: int = 0) -> dict[str, object]:
    runs = cast("list[object]", prompt["runs"])
    assert is_string_key_mapping(runs[index])
    return dict(cast("Mapping[str, object]", runs[index]))


def _replace_run(document: dict[str, object], run: dict[str, object], index: int = 0) -> None:
    prompts = cast("list[object]", document["prompts"])
    prompt = _prompt(document)
    runs = cast("list[object]", prompt["runs"])
    runs[index] = run
    prompt["runs"] = runs
    prompts[0] = prompt


def _document() -> dict[str, object]:
    return copy.deepcopy(cast("dict[str, object]", bonsai.load_reference()))


def test_checked_in_reference_is_valid() -> None:
    document = bonsai.load_reference()

    assert bonsai.is_reference(document)
    assert document["format_version"] == 2
    assert document["reference_acceptance"]["complete"] is False
    assert document["reference_acceptance"]["matrix_complete"] is False


def test_checked_in_reference_accounts_for_the_full_run_matrix() -> None:
    document = bonsai.load_reference()
    matrix = document["run_matrix"]
    cells = matrix["cells"]

    assert len(cells) == 12
    assert (
        matrix["captured_cells"],
        matrix["partial_cells"],
        matrix["blocked_cells"],
        matrix["not_applicable_cells"],
    ) == (
        7,
        0,
        1,
        4,
    )
    statuses = {(cell["runtime"], cell["model"], cell["mtp"]): cell["status"] for cell in cells}
    assert statuses[("stock", "q2_0", "on")] == "captured"
    assert statuses[("prism", "q2_0", "on")] == "captured"
    assert statuses[("prism", "cuda", "on")] == "captured"
    assert statuses[("stock", "q2_0", "off")] == "captured"
    assert statuses[("prism", "q2_0", "off")] == "captured"
    assert statuses[("prism", "metal", "off")] == "captured"
    assert statuses[("prism", "metal", "on")] == "captured"
    assert statuses[("stock", "metal", "off")] == "not-applicable"
    assert {cell["status"] for cell in cells if cell["backend"] == "metal"} == {"captured"}


def test_checked_in_reference_stores_recomputable_comparisons() -> None:
    document = bonsai.load_reference()
    comparisons = document["packing_comparison"]["comparisons"]

    assert len(comparisons) == 15
    for prompt_id in _PROMPTS:
        records = [record for record in comparisons if record["prompt"] == prompt_id]
        assert {record["packing"] for record in records} == {"PQ2_0", "PTQ1_0"}
        for record in records:
            deltas = [
                abs(baseline - candidate)
                for baseline, candidate in zip(record["baseline_logprobs"], record["candidate_logprobs"], strict=True)
            ]
            assert record["max_abs_logprob_delta"] == max(deltas)
            assert record["common_token_ids"] and len(record["common_token_ids"]) == len(record["baseline_logprobs"])
            if record["token_comparison"] == "text":
                assert record["candidate_token_ids"] == []
                assert record["baseline_text"] == record["candidate_text"]
    assert len(document["runtime_comparison"]["comparisons"]) == 5
    assert {record["capture_backend"] for record in comparisons} == {"cuda", "metal"}
    metal_pq2 = [
        record for record in comparisons if record["packing"] == "PQ2_0" and record["capture_backend"] == "metal"
    ]
    assert len(metal_pq2) == len(_PROMPTS)
    assert all(record["token_comparison"] == "token_ids" for record in metal_pq2)
    assert all(record["token_mismatches"] == 0 for record in metal_pq2)
    assert {record["capture_backend"] for record in document["runtime_comparison"]["comparisons"]} == {"cpu"}


def test_native_tool_render_request_reproduces_stored_render() -> None:
    document = bonsai.load_reference()
    prompt = next(prompt for prompt in document["prompts"] if prompt["id"] == "native-tool")
    tool = prompt["tools"][0]
    wire_tool = {
        "type": "function",
        "function": {
            "name": tool["name"],
            "description": tool["description"],
            "parameters": json.loads(tool["parameters_json"]),
        },
    }

    payload = prompt["render_request"]["payload"]
    assert payload["tools"] == [wire_tool]
    environment = jinja2.Environment()
    environment.policies["json.dumps_kwargs"] = {"sort_keys": False}
    rendered = environment.from_string(document["chat_template"]["text"]).render(
        messages=payload["messages"],
        tools=payload["tools"],
        add_generation_prompt=True,
        **payload["chat_template_kwargs"],
    )
    assert rendered == prompt["rendered"]


def test_matrix_completion_counts_not_applicable_cells() -> None:
    document = _document()
    matrix = _mapping(document, "run_matrix")
    cells = cast("list[dict[str, object]]", matrix["cells"])
    for cell in cells:
        if cell["status"] == "blocked":
            cell["status"] = "not-applicable"
            cell["run_ids"] = []
            cell["prompts_captured"] = []
            cell["missing_prompts"] = list(_PROMPTS)
            cell["blocked_reason"] = "not applicable"
    matrix["captured_cells"] = 7
    matrix["partial_cells"] = 0
    matrix["blocked_cells"] = 0
    matrix["not_applicable_cells"] = 5
    matrix["complete"] = True
    assert bonsai.is_run_matrix(matrix)

    converted = next(cell for cell in cells if cell["status"] == "not-applicable")
    converted["status"] = "blocked"
    converted["blocked_reason"] = "capture unavailable"
    matrix["captured_cells"] = 7
    matrix["blocked_cells"] = 1
    matrix["not_applicable_cells"] = 4
    matrix["complete"] = True
    assert not bonsai.is_run_matrix(matrix)

    matrix["complete"] = False
    assert bonsai.is_run_matrix(matrix)


def test_reference_rejects_cuda_capture_reclassified_as_metal() -> None:
    document = _document()
    packing = _mapping(document, "packing_comparison")
    comparisons = cast("list[dict[str, object]]", packing["comparisons"])
    record = next(record for record in comparisons if record["packing"] == "PQ2_0")
    assert record["capture_backend"] == "cuda"
    record["capture_backend"] = "metal"

    assert not bonsai.is_reference(document)


def test_reference_rejects_cuda_pq2_0_capture_reclassified_as_cpu() -> None:
    document = _document()
    packing = _mapping(document, "packing_comparison")
    comparisons = cast("list[dict[str, object]]", packing["comparisons"])
    record = next(record for record in comparisons if record["packing"] == "PQ2_0")
    assert record["capture_backend"] == "cuda"
    record["capture_backend"] = "cpu"

    assert not bonsai.is_reference(document)


def test_reference_rejects_pq2_0_capture_backed_by_a_cpu_run() -> None:
    document = _document()
    prompt = _prompt(document)
    cpu_run = _run(prompt)
    cpu_run["id"] = "prism-metal-off-cpu-ordinary"
    cpu_run["model"] = "metal"
    cpu_run["packing"] = "PQ2_0"
    cpu_run["mtp"] = "off"
    cpu_run["device"] = "cpu"
    cpu_run["mtp_drafts_offered"] = 0
    cpu_run["mtp_drafts_accepted"] = 0
    prompt_runs = cast("list[object]", prompt["runs"])
    prompt_runs.append(cpu_run)
    prompt["runs"] = prompt_runs

    packing = _mapping(document, "packing_comparison")
    comparisons = cast("list[dict[str, object]]", packing["comparisons"])
    record = next(record for record in comparisons if (record["prompt"], record["packing"]) == ("ordinary", "PQ2_0"))
    record["capture_backend"] = "cpu"

    assert not bonsai.is_reference(document)


def test_reference_rejects_metal_pq2_comparison_without_token_ids() -> None:
    document = _document()
    packing = _mapping(document, "packing_comparison")
    comparisons = cast("list[dict[str, object]]", packing["comparisons"])
    record = next(
        record
        for record in comparisons
        if (record["prompt"], record["packing"], record["capture_backend"]) == ("ordinary", "PQ2_0", "metal")
    )
    record["candidate_token_ids"] = []
    record["token_comparison"] = "text"

    assert not bonsai.is_reference(document)


def test_checked_in_reference_closes_metal_gates_and_keeps_other_blockers() -> None:
    document = bonsai.load_reference()
    gates = " ".join(document["reference_acceptance"]["blocked_gates"])

    for required in bonsai_reference._REQUIRED_BLOCKED_GATES:
        assert f"{required}:" in gates
    for closed in bonsai_reference._CLOSED_METAL_GATES:
        assert f"{closed}:" not in gates
    assert document["numerical_tolerances"]["q2_0_vs_default_packing"]["max_token_mismatches"] == 0
    assert document["packing_comparison"]["equivalent"] is True
    assert document["build_identity"]["prism_metal"]["executed"] is True
    assert document["backend_environment"]["metal"]["executed"] is True
    assert all(run["selected_logits"] is None for prompt in document["prompts"] for run in prompt["runs"])


def test_reference_rejects_cpu_device_for_metal_capture() -> None:
    document = bonsai.load_reference()
    run = next(
        run for prompt in document["prompts"] for run in prompt["runs"] if run["id"] == "stock-q2_0-off-ordinary"
    )
    run["device"] = "cpu"

    assert not bonsai.is_reference(document)


def test_reference_rejects_missing_stock_metal_evidence() -> None:
    document = bonsai.load_reference()
    document["backend_environment"]["metal"]["notes"] = "Only PrismML was executed on Metal."

    assert not bonsai.is_reference(document)


@pytest.mark.parametrize(
    "run_id",
    ["stock-q2_0-off-ordinary", "prism-q2_0-off-ordinary", "prism-metal-on-ordinary"],
)
@pytest.mark.parametrize("field", ["token_ids", "selected_logprobs"])
def test_reference_rejects_unbound_metal_capture_mutations(run_id: str, field: str) -> None:
    document = bonsai.load_reference()
    run = next(run for prompt in document["prompts"] for run in prompt["runs"] if run["id"] == run_id)
    if field == "token_ids":
        run["token_ids"] = [0]
    else:
        run["selected_logprobs"] = [-999.0] * len(run["selected_logprobs"])

    assert not bonsai.is_reference(document)


def test_reference_rejects_missing_required_blocked_gates() -> None:
    for gate in ("prism-ptq1_0-mtp-off-run", "consumer-cuda-profile"):
        document = bonsai.load_reference()
        document["reference_acceptance"]["blocked_gates"].remove(
            next(blocked for blocked in document["reference_acceptance"]["blocked_gates"] if blocked.startswith(gate))
        )

        assert not bonsai.is_reference(document), gate


def test_reference_rejects_unknown_top_level_field() -> None:
    document = _document()
    document["unknown"] = True

    assert not bonsai.is_reference(document)


def test_reference_rejects_unknown_nested_field() -> None:
    document = _document()
    models = _mapping(document, "models")
    metal = _mapping(models, "metal")
    metal["unknown"] = True
    models["metal"] = metal
    document["models"] = models

    assert not bonsai.is_reference(document)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("size_bytes", "1"),
        ("revision", 7),
    ],
)
def test_reference_rejects_wrong_model_scalar_types(field: str, value: object) -> None:
    document = _document()
    models = _mapping(document, "models")
    metal = _mapping(models, "metal")
    metal[field] = value
    models["metal"] = metal
    document["models"] = models

    assert not bonsai.is_reference(document)


def test_reference_rejects_wrong_list_types() -> None:
    document = _document()
    prompts = cast("list[object]", document["prompts"])
    prompt = _prompt(document)
    prompt["token_ids"] = "1,2,3"
    prompts[0] = prompt

    assert not bonsai.is_reference(document)


@pytest.mark.parametrize(
    "sha256",
    ["a" * 63, "A" * 64, "g" * 64],
)
def test_reference_rejects_invalid_model_hash(sha256: str) -> None:
    document = _document()
    models = _mapping(document, "models")
    metal = _mapping(models, "metal")
    target = _mapping(metal, "target")
    target["sha256"] = sha256
    metal["target"] = target
    models["metal"] = metal
    document["models"] = models

    assert not bonsai.is_reference(document)


@pytest.mark.parametrize(
    ("role", "field", "value"),
    [
        ("metal", "quantization", "PTQ1_0"),
        ("cuda", "quantization", "PQ2_0"),
        ("q2_0", "architecture", "qwen35"),
        ("metal", "path_env", "BONSAI25_PTQ1_0_MTP"),
    ],
)
def test_reference_rejects_invalid_target_identity(role: str, field: str, value: str) -> None:
    document = _document()
    models = _mapping(document, "models")
    model = _mapping(models, role)
    target = _mapping(model, "target")
    target[field] = value
    model["target"] = target
    models[role] = model
    document["models"] = models

    assert not bonsai.is_reference(document)


def test_reference_rejects_invalid_backend_identity() -> None:
    document = _document()
    environments = _mapping(document, "backend_environment")
    cuda = _mapping(environments, "cuda")
    cuda["backend"] = "metal"
    environments["cuda"] = cuda
    document["backend_environment"] = environments

    assert not bonsai.is_reference(document)


def test_reference_rejects_invalid_build_backend() -> None:
    document = _document()
    builds = _mapping(document, "build_identity")
    prism_metal = _mapping(builds, "prism_metal")
    prism_metal["backend"] = "cuda"
    builds["prism_metal"] = prism_metal
    document["build_identity"] = builds

    assert not bonsai.is_reference(document)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1.0])
def test_reference_rejects_invalid_tolerance(value: float) -> None:
    document = _document()
    tolerances = _mapping(document, "numerical_tolerances")
    stock = _mapping(tolerances, "stock_vs_prism_q2_0")
    stock["max_abs_logprob_delta"] = value
    tolerances["stock_vs_prism_q2_0"] = stock
    document["numerical_tolerances"] = tolerances

    assert not bonsai.is_reference(document)


def test_zero_baseline_logprob_is_rejected_without_division_error() -> None:
    document = bonsai.load_reference()
    record = document["packing_comparison"]["comparisons"][0]
    record["baseline_logprobs"][0] = 0.0
    record["candidate_logprobs"][0] = 1.0

    observed = bonsai_reference._observed_delta([record])
    assert not bonsai_reference._tolerance_covers(
        document["numerical_tolerances"]["q2_0_vs_default_packing"],
        observed,
    )
    record["candidate_logprobs"][0] = 0.0
    observed = bonsai_reference._observed_delta([record])
    assert observed[1] == 0.0
    assert bonsai_reference._tolerance_covers(
        document["numerical_tolerances"]["q2_0_vs_default_packing"],
        observed,
    )


def test_reference_rejects_tolerance_below_observed_delta() -> None:
    document = _document()
    tolerances = _mapping(document, "numerical_tolerances")
    stock = _mapping(tolerances, "stock_vs_prism_q2_0")
    stock["max_abs_logprob_delta"] = 0.001
    tolerances["stock_vs_prism_q2_0"] = stock
    document["numerical_tolerances"] = tolerances

    assert not bonsai.is_reference(document)


def test_reference_rejects_missing_build_identity() -> None:
    document = _document()
    builds = _mapping(document, "build_identity")
    del builds["prism_cuda"]
    document["build_identity"] = builds

    assert not bonsai.is_reference(document)


def test_reference_rejects_unexecuted_oracle_build() -> None:
    document = _document()
    builds = _mapping(document, "build_identity")
    executed = _mapping(builds, "executed_prism_cuda")
    executed["executed"] = False
    builds["executed_prism_cuda"] = executed
    document["build_identity"] = builds

    assert not bonsai.is_reference(document)


@pytest.mark.parametrize(("field", "value"), [("mtp_drafts_accepted", 0), ("mtp_drafts_offered", 0)])
def test_reference_rejects_zero_oracle_mtp_acceptance(field: str, value: int) -> None:
    document = _document()
    run = _run(_prompt(document))
    run[field] = value
    _replace_run(document, run)

    assert not bonsai.is_reference(document)


def test_reference_rejects_accepted_drafts_above_offered() -> None:
    document = _document()
    run = _run(_prompt(document))
    run["mtp_drafts_accepted"] = 99
    _replace_run(document, run)

    assert not bonsai.is_reference(document)


def test_reference_requires_every_reference_prompt() -> None:
    document = _document()
    prompts = cast("list[object]", document["prompts"])
    del prompts[-1]

    assert not bonsai.is_reference(document)


def test_reference_rejects_non_finite_selected_logprobs() -> None:
    document = _document()
    run = _run(_prompt(document))
    run["selected_logprobs"] = [float("nan")]
    _replace_run(document, run)

    assert not bonsai.is_reference(document)


def test_reference_rejects_misaligned_selected_values() -> None:
    document = _document()
    run = _run(_prompt(document))
    run["selected_token_ids"] = cast("list[int]", run["selected_token_ids"])[:-1]
    _replace_run(document, run)

    assert not bonsai.is_reference(document)


def test_reference_rejects_unlabelled_selected_logits_substitution() -> None:
    document = _document()
    run = _run(_prompt(document))
    run["selected_logits"] = run["selected_logprobs"]
    _replace_run(document, run)

    assert not bonsai.is_reference(document)


def test_reference_rejects_missing_matrix_cell() -> None:
    document = _document()
    matrix = _mapping(document, "run_matrix")
    cells = cast("list[object]", matrix["cells"])
    del cells[0]
    document["run_matrix"] = matrix

    assert not bonsai.is_reference(document)


def test_reference_rejects_complete_acceptance_with_blocked_gates() -> None:
    document = _document()
    acceptance = _mapping(document, "reference_acceptance")
    acceptance["complete"] = True
    document["reference_acceptance"] = acceptance

    assert not bonsai.is_reference(document)


def test_reference_rejects_missing_packing_comparison() -> None:
    document = _document()
    packing = _mapping(document, "packing_comparison")
    comparisons = cast("list[object]", packing["comparisons"])
    del comparisons[0]
    document["packing_comparison"] = packing

    assert not bonsai.is_reference(document)


def test_reference_rejects_unrecomputable_delta() -> None:
    document = _document()
    packing = _mapping(document, "packing_comparison")
    comparisons = cast("list[object]", packing["comparisons"])
    assert is_string_key_mapping(comparisons[0])
    record = dict(comparisons[0])
    record["max_abs_logprob_delta"] = 0.5
    comparisons[0] = record
    document["packing_comparison"] = packing

    assert not bonsai.is_reference(document)


def test_reference_rejects_mismatched_candidate_tokens() -> None:
    document = _document()
    packing = _mapping(document, "packing_comparison")
    comparisons = cast("list[object]", packing["comparisons"])
    assert is_string_key_mapping(comparisons[1])
    record = dict(comparisons[1])
    record["candidate_token_ids"] = cast("list[int]", record["candidate_token_ids"])[:-1]
    comparisons[1] = record
    document["packing_comparison"] = packing

    assert not bonsai.is_reference(document)


def test_reference_rejects_chat_template_hash_mismatch() -> None:
    document = _document()
    template = _mapping(document, "chat_template")
    template["text"] = cast("str", template["text"]) + " "
    document["chat_template"] = template

    assert not bonsai.is_reference(document)


def test_reference_rejects_missing_completion_request() -> None:
    document = _document()
    run = _run(_prompt(document))
    del run["request"]
    _replace_run(document, run)

    assert not bonsai.is_reference(document)


def test_reference_rejects_unverified_model_hashes() -> None:
    document = _document()
    acceptance = _mapping(document, "reference_acceptance")
    acceptance["model_hashes_match"] = False
    document["reference_acceptance"] = acceptance

    assert not bonsai.is_reference(document)


def test_fingerprint_matches_bonsai_with_and_without_mtp() -> None:
    document = bonsai.load_reference()
    inventory = copy.deepcopy(document["tensor_inventory"]["q2_0"])

    assert bonsai.matches_bonsai_fingerprint(inventory)
    without_mtp = copy.deepcopy(inventory)
    without_mtp["tensors"] = [tensor for tensor in without_mtp["tensors"] if not tensor["mtp_only"]]
    without_mtp["mtp_only_tensors"] = []
    without_mtp["higher_precision_tensors"] = [
        name for name in without_mtp["higher_precision_tensors"] if name in {t["name"] for t in without_mtp["tensors"]}
    ]
    assert bonsai.matches_bonsai_fingerprint(without_mtp)


@pytest.mark.parametrize("with_mtp", [False, True])
def test_fingerprint_rejects_qwen_with_and_without_mtp(with_mtp: bool) -> None:
    tensors: list[dict[str, object]] = [
        {"name": "output.weight", "shape": [5120, 248320], "dtype": "Q4_K_M", "transform": None}
    ]
    if with_mtp:
        tensors.append({"name": "blk.64.ffn_up.weight", "shape": [5120, 5120], "dtype": "F32", "transform": None})
    qwen: dict[str, object] = {
        "architecture": "qwen35",
        "context": {},
        "chat_template_sha256": "a" * 64,
        "hadamard": {},
        "tensors": tensors,
        "mtp_only_tensors": [],
        "higher_precision_tensors": [],
        "tied_output": True,
        "draft_vocabulary": {"shared_with_target": True, "size": 248320, "mapping": None},
        "fingerprint": {
            "architecture": "qwen35",
            "variant": "bonsai25",
            "required_metadata": [],
            "required_tensors": [],
            "required_mtp_tensors": [],
            "mtp_independent": True,
        },
    }

    assert not bonsai.matches_bonsai_fingerprint(qwen)


def test_fingerprint_rejects_sign_table_change() -> None:
    document = bonsai.load_reference()
    inventory = copy.deepcopy(document["tensor_inventory"]["q2_0"])
    inventory["hadamard"]["sign_values"][0] *= -1

    assert not bonsai.matches_bonsai_fingerprint(inventory)


def test_fingerprint_requires_sign_metadata() -> None:
    document = bonsai.load_reference()
    inventory = copy.deepcopy(document["tensor_inventory"]["q2_0"])
    inventory["fingerprint"]["required_metadata"] = [
        entry
        for entry in inventory["fingerprint"]["required_metadata"]
        if entry["key"] != "prism.hadamard.sign_table_sha256"
    ]

    assert not bonsai.matches_bonsai_fingerprint(inventory)
    assert not bonsai.is_model_inventory(inventory)


def test_fingerprint_requires_transform_shape_and_dtype() -> None:
    document = bonsai.load_reference()
    inventory = copy.deepcopy(document["tensor_inventory"]["q2_0"])
    required = inventory["fingerprint"]["required_tensors"][0]
    required["shape"] = [1, 1]
    assert not bonsai.matches_bonsai_fingerprint(inventory)


def test_chat_template_text_matches_inventory_hash() -> None:
    document = bonsai.load_reference()
    template = document["chat_template"]

    assert hashlib.sha256(template["text"].encode()).hexdigest() == template["sha256"]
    assert all(
        inventory["chat_template_sha256"] == template["sha256"] for inventory in document["tensor_inventory"].values()
    )


def test_bonsai_corpus_accepts_matching_targets() -> None:
    document = {
        "format_version": 1,
        "targets": {
            "metal": _target("BONSAI25_PQ2_0_MTP", "4" * 64, "PQ2_0"),
            "cuda": _target("BONSAI25_PTQ1_0_MTP", "5" * 64, "PTQ1_0"),
        },
        "cases": [
            {
                "name": "ordinary",
                "prompt": "Reply with exactly: OK",
                "seed": 1,
                "temperature": 0.0,
                "max_tokens": 8,
                "branches": ["anchor"],
            },
        ],
    }

    assert bonsai.is_bonsai_corpus(document)


def test_bonsai_corpus_rejects_swapped_backend_target() -> None:
    document = {
        "format_version": 1,
        "targets": {
            "metal": _target("BONSAI25_PQ2_0_MTP", "4" * 64, "PTQ1_0"),
            "cuda": _target("BONSAI25_PTQ1_0_MTP", "5" * 64, "PTQ1_0"),
        },
        "cases": [],
    }

    assert not bonsai.is_bonsai_corpus(document)


def test_bonsai_corpus_rejects_invalid_case() -> None:
    document = {
        "format_version": 1,
        "targets": {
            "metal": _target("BONSAI25_PQ2_0_MTP", "4" * 64, "PQ2_0"),
            "cuda": _target("BONSAI25_PTQ1_0_MTP", "5" * 64, "PTQ1_0"),
        },
        "cases": [
            {
                "name": "ordinary",
                "prompt": "Reply with exactly: OK",
                "seed": 1,
                "temperature": float("nan"),
                "max_tokens": 8,
                "branches": ["anchor"],
            },
        ],
    }

    assert not bonsai.is_bonsai_corpus(document)


def test_qwen_corpus_validation_still_rejects_malformed_documents() -> None:
    document: dict[str, object] = {
        "format_version": 1,
        "target": {
            "architecture": "qwen35",
            "path_env": "SATYRN_TEST_MODEL",
            "sha256": "a" * 64,
            "quantization": "Q4_K_M",
            "sampling_defaults": _sampling(),
        },
        "drafter": {
            "path_env": "SATYRN_TEST_DRAFTER",
            "sha256": "b" * 64,
            "quantization": "Q4_0",
        },
        "cases": [],
    }

    assert is_corpus(copy.deepcopy(document))
    malformed = copy.deepcopy(document)
    target = _mapping(malformed, "target")
    defaults = _mapping(target, "sampling_defaults")
    defaults["temperature"] = float("nan")
    target["sampling_defaults"] = defaults
    malformed["target"] = target
    assert not is_corpus(malformed)
    malformed = copy.deepcopy(document)
    target = _mapping(malformed, "target")
    target["sha256"] = "A" * 64
    malformed["target"] = target
    assert not is_corpus(malformed)
    malformed = copy.deepcopy(document)
    malformed["cases"] = [
        {
            "name": "malformed",
            "prompt": "prompt",
            "seed": 1,
            "temperature": 0.0,
            "max_tokens": 1,
            "branches": ["not-a-branch"],
        }
    ]
    assert not is_corpus(malformed)
