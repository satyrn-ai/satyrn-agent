"""Cross-field validation and loading for the Bonsai reference."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TypeIs, cast

from ds4py._json import is_string_key_mapping

from tests.e2e.corpus import (
    CorpusCase,
    is_corpus_case,
    is_sha256,
    is_target_identity,
)

from .schema import (
    _CLOSED_METAL_GATES,
    _MODEL_PACKINGS,
    _MODEL_PATH_ENVS,
    _PROMPT_IDS,
    _REQUIRED_BLOCKED_GATES,
    CORPUS_PATH,
    REFERENCE_PATH,
    BackendEnvironment,
    BonsaiCorpus,
    BonsaiCorpusTargets,
    BuildIdentity,
    Device,
    NumericalTolerances,
    PackingComparison,
    PackingDelta,
    PromptSpec,
    Reference,
    ReferenceAcceptance,
    ReferenceRun,
    RunMatrix,
    RuntimeComparison,
    RuntimePins,
    ToleranceSet,
)
from .validation import (
    _bonsai_sampling_defaults,
    _has_keys,
    _nonempty_string,
    is_backend_environment,
    is_build_identity,
    is_model_inventory,
    is_models,
    is_numerical_tolerances,
    is_packing_comparison,
    is_prompt_spec,
    is_reference_acceptance,
    is_run_matrix,
    is_runtime_comparison,
    is_runtime_pins,
)


def _run_index(prompts: list[PromptSpec]) -> dict[str, ReferenceRun]:
    return {run["id"]: run for prompt in prompts for run in prompt["runs"]}


def _relative_delta(record: PackingDelta) -> float:
    delta = abs(record["baseline_logprobs"][0] - record["candidate_logprobs"][0])
    baseline = abs(record["baseline_logprobs"][0])
    if baseline == 0.0:
        return 0.0 if delta == 0.0 else float("inf")
    return delta / baseline


def _observed_delta(comparisons: list[PackingDelta]) -> tuple[float, float, int]:
    max_abs = max(record["max_abs_logprob_delta"] for record in comparisons)
    max_rel = max(_relative_delta(record) for record in comparisons)
    mismatches = max(record["token_mismatches"] for record in comparisons)
    return max_abs, max_rel, mismatches


def _tolerance_covers(tolerance: ToleranceSet, observed: tuple[float, float, int]) -> bool:
    max_abs, max_rel, mismatches = observed
    if max_abs > tolerance["max_abs_logprob_delta"] or max_rel > tolerance["max_rel_logprob_delta"]:
        return False
    allowed = tolerance["max_token_mismatches"]
    return allowed is None or mismatches <= allowed


def _capture_pair_matches(baseline: ReferenceRun, candidate: ReferenceRun, tolerance: ToleranceSet) -> bool:
    if (
        baseline["token_ids"] != candidate["token_ids"]
        or baseline["selected_token_ids"] != candidate["selected_token_ids"]
    ):
        return False
    max_abs = 0.0
    max_rel = 0.0
    for baseline_value, candidate_value in zip(
        baseline["selected_logprobs"], candidate["selected_logprobs"], strict=True
    ):
        delta = abs(baseline_value - candidate_value)
        max_abs = max(max_abs, delta)
        if baseline_value == 0.0:
            if delta != 0.0:
                return False
        else:
            max_rel = max(max_rel, delta / abs(baseline_value))
    return _tolerance_covers(tolerance, (max_abs, max_rel, 0))


def _metal_captures_match(runs: dict[str, ReferenceRun], tolerances: NumericalTolerances) -> bool:
    for prompt_id in _PROMPT_IDS:
        stock_off = runs.get(f"stock-q2_0-off-{prompt_id}")
        prism_off = runs.get(f"prism-q2_0-off-{prompt_id}")
        metal_off = runs.get(f"prism-metal-off-{prompt_id}")
        metal_on = runs.get(f"prism-metal-on-{prompt_id}")
        if stock_off is None or prism_off is None or metal_off is None or metal_on is None:
            return False
        if not _capture_pair_matches(stock_off, prism_off, tolerances["stock_vs_prism_q2_0"]):
            return False
        if not _capture_pair_matches(prism_off, metal_off, tolerances["q2_0_vs_default_packing"]):
            return False
        if not _capture_pair_matches(metal_off, metal_on, tolerances["q2_0_vs_default_packing"]):
            return False
    return True


def _capture_backend_is_executed(backend: Device, builds: BuildIdentity, environment: BackendEnvironment) -> bool:
    if backend == "cpu":
        return builds["stock_cuda"]["executed"] is True
    if backend == "cuda":
        return environment["cuda"]["executed"] is True and builds["executed_prism_cuda"]["executed"] is True
    return environment["metal"]["executed"] is True and builds["prism_metal"]["executed"] is True


def _comparison_has_capture_identity(
    record: PackingDelta, prompt_runs: list[ReferenceRun], runs: dict[str, ReferenceRun]
) -> bool:
    backend = record["capture_backend"]
    if record["kind"] == "runtime":
        candidate = runs.get(f"stock-q2_0-on-{record['prompt']}")
        return candidate is not None and candidate["device"] == backend
    if record["packing"] == "PTQ1_0":
        candidate = runs.get(f"prism-cuda-on-{record['prompt']}")
        return candidate is not None and candidate["device"] == backend
    if backend == "cuda":
        # The retained PQ2_0 MTP-off CUDA capture is auxiliary and has no ReferenceRun.
        return True
    if backend == "cpu":
        return False
    return any(
        run["runtime"] == "prism" and run["model"] == "metal" and run["mtp"] == "off" and run["device"] == backend
        for run in prompt_runs
    )


def _prompt_is_complete(prompt: PromptSpec) -> bool:
    return (
        all(run["request"]["payload"]["prompt"] == prompt["rendered"] for run in prompt["runs"])
        and any(run["oracle"] for run in prompt["runs"])
        and all(run["selected_logits"] is None for run in prompt["runs"])
    )


def _reference_prompts(value: object) -> tuple[list[PromptSpec], dict[str, ReferenceRun]] | None:
    if not is_string_key_mapping(value):
        return None
    prompt_values = value.get("prompts")
    if not isinstance(prompt_values, list) or not all(is_prompt_spec(prompt) for prompt in prompt_values):
        return None
    prompts = cast("list[PromptSpec]", prompt_values)
    prompt_ids = [prompt["id"] for prompt in prompts]
    runs = _run_index(prompts)
    if set(prompt_ids) != _PROMPT_IDS or len(prompt_ids) != len(_PROMPT_IDS):
        return None
    if len(runs) != sum(len(prompt["runs"]) for prompt in prompts):
        return None
    if not all(_prompt_is_complete(prompt) for prompt in prompts):
        return None
    return prompts, runs


def _matrix_matches(matrix: RunMatrix, runs: dict[str, ReferenceRun], environment: BackendEnvironment) -> bool:
    cells = matrix["cells"]
    if len(cells) != len({"stock", "prism"}) * len(_MODEL_PACKINGS) * len({"off", "on"}):
        return False
    seen: set[tuple[str, str, str]] = set()
    for cell in cells:
        key = (cell["runtime"], cell["model"], cell["mtp"])
        if key in seen:
            return False
        seen.add(key)
        expected_backend = (
            "metal"
            if (cell["model"] == "metal" and cell["runtime"] == "prism")
            or (cell["model"] == "q2_0" and cell["mtp"] == "off")
            else "cuda"
        )
        matching = {
            run["id"]
            for run in runs.values()
            if run["runtime"] == cell["runtime"] and run["model"] == cell["model"] and run["mtp"] == cell["mtp"]
        }
        captured_invalid = cell["status"] == "captured" and (
            set(cell["run_ids"]) != matching
            or set(cell["prompts_captured"]) != _PROMPT_IDS
            or (expected_backend == "metal" and any(runs[run_id]["device"] != expected_backend for run_id in matching))
        )
        stock_evidence_missing = (
            cell["status"] == "captured"
            and cell["runtime"] == "stock"
            and expected_backend == "metal"
            and "stock llama.cpp servers executed on Metal" not in environment["metal"]["notes"]
        )
        uncaptured_invalid = cell["status"] != "captured" and bool(cell["run_ids"])
        if cell["backend"] != expected_backend or captured_invalid or stock_evidence_missing or uncaptured_invalid:
            return False
    return True


def _packing_record_matches(
    record: PackingDelta,
    baseline: ReferenceRun,
    ptq: ReferenceRun,
    metal: ReferenceRun | None,
) -> bool:
    if (
        record["baseline_logprobs"] != baseline["selected_logprobs"]
        or record["baseline_token_ids"] != baseline["token_ids"]
    ):
        return False
    if record["packing"] == "PTQ1_0":
        return (
            record["candidate_logprobs"] == ptq["selected_logprobs"]
            and record["candidate_token_ids"] == ptq["token_ids"]
        )
    if record["capture_backend"] == "cuda":
        return record["token_comparison"] == "text"
    return (
        metal is not None
        and record["token_comparison"] == "token_ids"
        and record["candidate_logprobs"] == metal["selected_logprobs"]
        and record["candidate_token_ids"] == metal["token_ids"]
        and record["common_token_ids"] == metal["selected_token_ids"]
    )


def _packing_prompt_matches(prompt_id: str, comparisons: list[PackingDelta], runs: dict[str, ReferenceRun]) -> bool:
    records = [record for record in comparisons if record["prompt"] == prompt_id]
    if {(record["packing"], record["capture_backend"]) for record in records} != {
        ("PQ2_0", "cuda"),
        ("PQ2_0", "metal"),
        ("PTQ1_0", "cuda"),
    }:
        return False
    baseline = runs.get(f"prism-q2_0-on-{prompt_id}")
    ptq = runs.get(f"prism-cuda-on-{prompt_id}")
    if baseline is None or ptq is None:
        return False
    metal = runs.get(f"prism-metal-off-{prompt_id}")
    return all(_packing_record_matches(record, baseline, ptq, metal) for record in records)


def _packing_matches(packing: PackingComparison, runs: dict[str, ReferenceRun]) -> bool:
    comparisons = packing["comparisons"]
    return len(comparisons) == len(_PROMPT_IDS) * 3 and all(
        _packing_prompt_matches(prompt_id, comparisons, runs) for prompt_id in _PROMPT_IDS
    )


def _runtime_matches(runtime: RuntimeComparison, runs: dict[str, ReferenceRun]) -> bool:
    if len(runtime["comparisons"]) != len(_PROMPT_IDS):
        return False
    for record in runtime["comparisons"]:
        baseline = runs.get(f"prism-q2_0-on-{record['prompt']}")
        stock = runs.get(f"stock-q2_0-on-{record['prompt']}")
        if baseline is None or stock is None:
            return False
        if (
            record["baseline_logprobs"] != baseline["selected_logprobs"]
            or record["candidate_logprobs"] != stock["selected_logprobs"]
            or record["candidate_token_ids"] != stock["token_ids"]
        ):
            return False
    return True


def _acceptance_matches(acceptance: ReferenceAcceptance, matrix: RunMatrix, prompt_ids: list[str]) -> bool:
    if acceptance["matrix_complete"] is not matrix["complete"]:
        return False
    if acceptance["complete"] is not (matrix["complete"] and not acceptance["blocked_gates"]):
        return False
    if acceptance["required_prompts"] != prompt_ids:
        return False
    blocked = acceptance["blocked_gates"]
    if any(not any(item.startswith(gate) for item in blocked) for gate in _REQUIRED_BLOCKED_GATES):
        return False
    return not any(any(item.startswith(gate) for item in blocked) for gate in _CLOSED_METAL_GATES)


@dataclass(frozen=True, slots=True)
class _ReferenceCore:
    runtime_pins: RuntimePins
    prompts: list[PromptSpec]
    runs: dict[str, ReferenceRun]
    matrix: RunMatrix
    packing: PackingComparison
    runtime: RuntimeComparison
    tolerances: NumericalTolerances


def _template_and_inventory_match(value: Mapping[str, object]) -> bool:
    template = value.get("chat_template")
    if not _has_keys(template, frozenset({"sha256", "text"})):
        return False
    text = template.get("text")
    digest = template.get("sha256")
    if not is_sha256(digest) or not _nonempty_string(text) or hashlib.sha256(text.encode()).hexdigest() != digest:
        return False
    inventory = value.get("tensor_inventory")
    if not _has_keys(inventory, frozenset(_MODEL_PACKINGS)):
        return False
    for role in _MODEL_PACKINGS:
        model_inventory = inventory.get(role)
        if not is_model_inventory(model_inventory) or model_inventory["chat_template_sha256"] != digest:
            return False
    return True


def _numerics_match(runtime: RuntimeComparison, packing: PackingComparison, tolerances: NumericalTolerances) -> bool:
    if not _tolerance_covers(tolerances["stock_vs_prism_q2_0"], _observed_delta(runtime["comparisons"])):
        return False
    packing_tolerance = tolerances["q2_0_vs_default_packing"]
    if not _tolerance_covers(packing_tolerance, _observed_delta(packing["comparisons"])):
        return False
    return packing_tolerance["max_token_mismatches"] == 0 and packing["equivalent"] is True


def _reference_prompt_matrix(
    value: Mapping[str, object],
) -> tuple[list[PromptSpec], dict[str, ReferenceRun], RunMatrix] | None:
    matrix = value.get("run_matrix")
    if not is_run_matrix(matrix):
        return None
    prompt_data = _reference_prompts(value)
    if prompt_data is None:
        return None
    prompts, runs = prompt_data
    environment = value.get("backend_environment")
    if not is_backend_environment(environment):
        return None
    if not _matrix_matches(matrix, runs, environment):
        return None
    return prompts, runs, matrix


def _reference_core(value: Mapping[str, object]) -> _ReferenceCore | None:
    runtime_pins = value.get("runtime_pins")
    if not is_runtime_pins(runtime_pins) or not is_models(value.get("models")):
        return None
    if not _template_and_inventory_match(value):
        return None
    prompt_matrix = _reference_prompt_matrix(value)
    if prompt_matrix is None:
        return None
    prompts, runs, matrix = prompt_matrix
    packing = value.get("packing_comparison")
    runtime = value.get("runtime_comparison")
    if (
        not is_packing_comparison(packing)
        or not _packing_matches(packing, runs)
        or not is_runtime_comparison(runtime)
        or not _runtime_matches(runtime, runs)
    ):
        return None
    tolerances = value.get("numerical_tolerances")
    if (
        not is_numerical_tolerances(tolerances)
        or not _numerics_match(runtime, packing, tolerances)
        or not _metal_captures_match(runs, tolerances)
    ):
        return None
    return _ReferenceCore(runtime_pins, prompts, runs, matrix, packing, runtime, tolerances)


def _capture_identities_match(core: _ReferenceCore, builds: BuildIdentity, environment: BackendEnvironment) -> bool:
    runs_by_prompt = {prompt["id"]: prompt["runs"] for prompt in core.prompts}
    for record in [*core.packing["comparisons"], *core.runtime["comparisons"]]:
        if not _capture_backend_is_executed(record["capture_backend"], builds, environment):
            return False
        if not _comparison_has_capture_identity(record, runs_by_prompt[record["prompt"]], core.runs):
            return False
    return True


def _identity_matches(value: Mapping[str, object], core: _ReferenceCore) -> bool:
    builds = value.get("build_identity")
    environment = value.get("backend_environment")
    if not is_build_identity(builds) or not is_backend_environment(environment):
        return False
    if builds["stock_cuda"]["commit"] != core.runtime_pins["stock"]["commit"]:
        return False
    for name in ("prism_cuda", "prism_metal", "executed_prism_cuda"):
        if builds[name]["commit"] != core.runtime_pins["prism"]["commit"]:
            return False
    if builds["executed_prism_cuda"]["executed"] is not True or builds["prism_cuda"]["executed"] is not False:
        return False
    if environment["metal"]["executed"] is False and any(
        cell["backend"] == "metal" and cell["status"] != "blocked" for cell in core.matrix["cells"]
    ):
        return False
    return _capture_identities_match(core, builds, environment)


def is_reference(value: object) -> TypeIs[Reference]:
    if not _has_keys(value, frozenset(Reference.__annotations__)) or value.get("format_version") != 2:
        return False
    core = _reference_core(value)
    if core is None or not _identity_matches(value, core):
        return False
    acceptance = value.get("reference_acceptance")
    if not is_reference_acceptance(acceptance):
        return False
    return _acceptance_matches(acceptance, core.matrix, [prompt["id"] for prompt in core.prompts])


# --- Loaders and live corpus validation --------------------------------------


def load_reference(path: Path = REFERENCE_PATH) -> Reference:
    data: object = json.loads(path.read_text())
    if not is_reference(data):
        raise ValueError(f"invalid Bonsai 2.5 reference contract: {path}")
    return data


def _bonsai_target(value: object) -> bool:
    if not is_target_identity(value):
        return False
    return value["architecture"] == "bonsai25" and _bonsai_sampling_defaults(value["sampling_defaults"])


def is_bonsai_corpus_targets(value: object) -> TypeIs[BonsaiCorpusTargets]:
    if not _has_keys(value, frozenset({"metal", "cuda"})):
        return False
    metal = value.get("metal")
    cuda = value.get("cuda")
    if not is_target_identity(metal) or not is_target_identity(cuda):
        return False
    return (
        _bonsai_target(metal)
        and _bonsai_target(cuda)
        and metal["quantization"] == "PQ2_0"
        and metal["path_env"] == _MODEL_PATH_ENVS["metal"]
        and cuda["quantization"] == "PTQ1_0"
        and cuda["path_env"] == _MODEL_PATH_ENVS["cuda"]
    )


def is_bonsai_corpus(value: object) -> TypeIs[BonsaiCorpus]:
    if not _has_keys(value, frozenset({"format_version", "targets", "cases"})) or value.get("format_version") != 1:
        return False
    if not is_bonsai_corpus_targets(value.get("targets")):
        return False
    cases = value.get("cases")
    return isinstance(cases, list) and all(is_corpus_case(case) for case in cases)


def load_bonsai_corpus(path: Path = CORPUS_PATH) -> BonsaiCorpus:
    data: object = json.loads(path.read_text())
    if not is_bonsai_corpus(data):
        raise ValueError(f"invalid Bonsai 2.5 live corpus: {path}")
    return data


def bonsai_corpus_cases() -> dict[str, CorpusCase]:
    return {case["name"]: case for case in load_bonsai_corpus()["cases"]}
