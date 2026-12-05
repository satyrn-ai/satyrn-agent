"""Node-local validators for the Bonsai reference document."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from typing import TypeIs, cast

from ds4py._json import is_string_key_mapping

from tests.e2e.corpus import (
    finite_number,
    is_sampling_defaults,
    is_sha256,
    is_target_identity,
    nonnegative_int,
    string_list,
)

from .schema import (
    _ACCEPTANCE_KEYS,
    _BACKEND_ENVIRONMENT_KEYS,
    _CUDA_FLAG_KEYS,
    _DRAFT_VOCABULARY_KEYS,
    _EXECUTED_BUILD_KEYS,
    _FINGERPRINT_KEYS,
    _HADAMARD_KEYS,
    _INVENTORY_KEYS,
    _MATRIX_CELL_KEYS,
    _MESSAGE_KEYS,
    _METADATA_KEYS,
    _METAL_FLAG_KEYS,
    _MODEL_FILENAMES,
    _MODEL_KEYS,
    _MODEL_PACKINGS,
    _MODEL_PATH_ENVS,
    _MODEL_REPOSITORY,
    _PACKING_DELTA_KEYS,
    _PRISM_CUDA_BUILD_KEYS,
    _PRISM_METAL_BUILD_KEYS,
    _PROMPT_IDS,
    _PROMPT_KEYS,
    _QWEN35_CONTEXT_KEYS,
    _REQUEST_KEYS,
    _REQUEST_PAYLOAD_KEYS,
    _REQUIRED_TENSOR_KEYS,
    _RUN_KEYS,
    _RUN_MATRIX_KEYS,
    _RUNTIME_COMPARISON_KEYS,
    _RUNTIME_PIN_KEYS,
    _STOCK_BUILD_KEYS,
    _TENSOR_KEYS,
    _TOLERANCE_KEYS,
    _TOOL_KEYS,
    _TRANSFORM_KEYS,
    Backend,
    BackendEnvironment,
    BackendEnvironmentEntry,
    BuildIdentity,
    ChatMessage,
    ContextMetadata,
    CudaBuildFlags,
    DraftVocabulary,
    Fingerprint,
    HadamardMetadata,
    MetadataEntry,
    MetalBuildFlags,
    ModelInventory,
    ModelPin,
    ModelRole,
    Models,
    NumericalTolerances,
    PackingComparison,
    PackingDelta,
    PrismCudaBuildIdentity,
    PrismMetalBuildIdentity,
    PromptSpec,
    ReferenceAcceptance,
    ReferenceRun,
    RenderRequest,
    RequestPayload,
    RequestSpec,
    RequiredTensor,
    RunMatrix,
    RunMatrixCell,
    RuntimeComparison,
    RuntimeName,
    RuntimePin,
    RuntimePins,
    StockCudaBuildIdentity,
    TensorEntry,
    ToleranceSet,
    ToolSpec,
    Transform,
    WireTool,
)


def _has_keys(value: object, keys: frozenset[str]) -> TypeIs[Mapping[str, object]]:
    return is_string_key_mapping(value) and set(value) == keys


def _nonempty_string(value: object) -> TypeIs[str]:
    return isinstance(value, str) and bool(value)


def _git_commit(value: object) -> TypeIs[str]:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{40}", value) is not None


def _int_list(value: object) -> TypeIs[list[int]]:
    return isinstance(value, list) and all(type(item) is int for item in value)


def _positive_int_list(value: object) -> TypeIs[list[int]]:
    return _int_list(value) and all(item > 0 for item in value)


def _float_list(value: object) -> TypeIs[list[float]]:
    return isinstance(value, list) and all(finite_number(item) for item in value)


def _metadata_value(kind: object, value: object) -> bool:  # noqa: PLR0911 - One branch per metadata kind.
    match kind:
        case "bool":
            return isinstance(value, bool)
        case "int":
            return type(value) is int
        case "float":
            return finite_number(value)
        case "string":
            return isinstance(value, str)
        case "int-list":
            return _int_list(value)
        case "string-list":
            return string_list(value)
        case "float-list":
            return _float_list(value)
        case _:
            return False


def is_metadata_entry(value: object) -> TypeIs[MetadataEntry]:
    if not _has_keys(value, _METADATA_KEYS):
        return False
    key = value.get("key")
    return _nonempty_string(key) and _metadata_value(value.get("value_type"), value.get("value"))


def is_context_metadata(value: object) -> TypeIs[ContextMetadata]:  # noqa: PLR0911 - Each field needs an independent runtime proof.
    if not _has_keys(value, _QWEN35_CONTEXT_KEYS):
        return False
    for key in (
        "block_count",
        "embedding_length",
        "feed_forward_length",
        "attention_head_count",
        "attention_head_count_kv",
        "attention_key_length",
        "attention_value_length",
        "rope_dimension_count",
        "ssm_conv_kernel",
        "ssm_state_size",
        "ssm_group_count",
        "ssm_time_step_rank",
        "ssm_inner_size",
        "full_attention_interval",
    ):
        field = value.get(key)
        if not nonnegative_int(field) or field == 0:
            return False
    nextn = value.get("nextn_predict_layers")
    if not nonnegative_int(nextn):
        return False
    context_length = value.get("context_length")
    if not nonnegative_int(context_length) or context_length == 0:
        return False
    sections = value.get("rope_dimension_sections")
    if not _int_list(sections) or len(sections) != 4 or any(section < 0 for section in sections):
        return False
    freq_base = value.get("rope_freq_base")
    if not finite_number(freq_base) or freq_base <= 0:
        return False
    epsilon = value.get("layer_norm_rms_epsilon")
    return finite_number(epsilon) and epsilon > 0


def is_hadamard_metadata(value: object) -> TypeIs[HadamardMetadata]:  # noqa: PLR0911 - Each field needs an independent runtime proof.
    if not _has_keys(value, _HADAMARD_KEYS):
        return False
    version = value.get("version")
    block_size = value.get("block_size")
    if not nonnegative_int(version) or version == 0:
        return False
    if not nonnegative_int(block_size) or block_size == 0:
        return False
    if not all(_nonempty_string(value.get(key)) for key in ("transform", "axis", "sign_mode")):
        return False
    if value.get("sign_mode") not in {"explicit", "implicit"}:
        return False
    widths = value.get("sign_widths")
    signs = value.get("sign_values")
    if not _positive_int_list(widths) or not _int_list(signs):
        return False
    if len(signs) != sum(widths) or not all(item in {-1, 1} for item in signs):
        return False
    weight_names = value.get("weight_names")
    inverse_names = value.get("inverse_weight_names")
    if not string_list(weight_names) or not weight_names:
        return False
    if not string_list(inverse_names):
        return False
    return isinstance(value.get("gdn_v_grouped"), bool) and isinstance(value.get("tied_output"), bool)


def is_draft_vocabulary(value: object) -> TypeIs[DraftVocabulary]:
    if not _has_keys(value, _DRAFT_VOCABULARY_KEYS):
        return False
    if not isinstance(value.get("shared_with_target"), bool):
        return False
    if not nonnegative_int(value.get("size")) or value.get("size") == 0:
        return False
    mapping = value.get("mapping")
    if mapping is not None and not _nonempty_string(mapping):
        return False
    return value.get("shared_with_target") is True or mapping is not None


def is_transform(value: object) -> TypeIs[Transform]:
    if not _has_keys(value, _TRANSFORM_KEYS):
        return False
    if value.get("kind") not in {"hadamard", "sign"}:
        return False
    if value.get("direction") not in {"forward", "inverse"}:
        return False
    if not nonnegative_int(value.get("block_size")) or value.get("block_size") == 0:
        return False
    sign_tensor = value.get("sign_tensor")
    return sign_tensor is None or _nonempty_string(sign_tensor)


def is_tensor_entry(value: object) -> TypeIs[TensorEntry]:
    return (
        _has_keys(value, _TENSOR_KEYS)
        and _nonempty_string(value.get("name"))
        and _positive_int_list(value.get("shape"))
        and bool(value.get("shape"))
        and _nonempty_string(value.get("dtype"))
        and (value.get("transform") is None or is_transform(value.get("transform")))
        and isinstance(value.get("mtp_only"), bool)
        and isinstance(value.get("higher_precision"), bool)
    )


def is_required_tensor(value: object) -> TypeIs[RequiredTensor]:
    return (
        _has_keys(value, _REQUIRED_TENSOR_KEYS)
        and _nonempty_string(value.get("name"))
        and _positive_int_list(value.get("shape"))
        and bool(value.get("shape"))
        and _nonempty_string(value.get("dtype"))
        and (value.get("transform") is None or is_transform(value.get("transform")))
    )


def is_fingerprint(value: object) -> TypeIs[Fingerprint]:
    if not _has_keys(value, _FINGERPRINT_KEYS):
        return False
    if not _nonempty_string(value.get("architecture")) or value.get("variant") != "bonsai25":
        return False
    required_metadata = value.get("required_metadata")
    if not isinstance(required_metadata, list) or not required_metadata:
        return False
    if not all(is_metadata_entry(entry) for entry in required_metadata):
        return False
    for key in ("required_tensors", "required_mtp_tensors"):
        entries = value.get(key)
        if not isinstance(entries, list) or not entries or not all(is_required_tensor(entry) for entry in entries):
            return False
    return value.get("mtp_independent") is True


def _sign_table_sha256(sign_values: list[int]) -> str:
    return hashlib.sha256(json.dumps(sign_values, separators=(",", ":")).encode()).hexdigest()


def _tensor_matches(required: RequiredTensor, tensor: TensorEntry) -> bool:
    return (
        tensor["name"] == required["name"]
        and tensor["shape"] == required["shape"]
        and tensor["dtype"] == required["dtype"]
        and tensor["transform"] == required["transform"]
    )


def matches_bonsai_fingerprint(inventory: object) -> bool:  # noqa: PLR0911 - Independent contract fields.
    if not _has_keys(inventory, _INVENTORY_KEYS):
        return False
    if inventory.get("architecture") != "qwen35":
        return False
    hadamard = inventory.get("hadamard")
    fingerprint = inventory.get("fingerprint")
    if not is_hadamard_metadata(hadamard) or not is_fingerprint(fingerprint):
        return False
    entries = {entry["key"]: entry["value"] for entry in fingerprint["required_metadata"]}
    expected = {
        "prism.hadamard.version": hadamard["version"],
        "prism.hadamard.block_size": hadamard["block_size"],
        "prism.hadamard.transform": hadamard["transform"],
        "prism.hadamard.axis": hadamard["axis"],
        "prism.hadamard.sign_mode": hadamard["sign_mode"],
        "prism.hadamard.sign_widths": hadamard["sign_widths"],
        "prism.hadamard.sign_table_sha256": _sign_table_sha256(hadamard["sign_values"]),
        "prism.hadamard.gdn_v_grouped": hadamard["gdn_v_grouped"],
        "prism.hadamard.tied_output": hadamard["tied_output"],
    }
    if entries != expected:
        return False
    tensor_values = inventory.get("tensors")
    if not isinstance(tensor_values, list) or not all(is_tensor_entry(tensor) for tensor in tensor_values):
        return False
    tensors = cast("list[TensorEntry]", tensor_values)
    by_name = {tensor["name"]: tensor for tensor in tensors}
    if len(by_name) != len(tensors):
        return False
    for required in fingerprint["required_tensors"]:
        tensor = by_name.get(required["name"])
        if tensor is None or not _tensor_matches(required, tensor):
            return False
    required_mtp = fingerprint["required_mtp_tensors"]
    present_mtp = [tensor for tensor in tensors if tensor["mtp_only"]]
    if not present_mtp:
        return True
    if any(
        required["name"] not in by_name or not _tensor_matches(required, by_name[required["name"]])
        for required in required_mtp
    ):
        return False
    return {tensor["name"] for tensor in present_mtp} == {required["name"] for required in required_mtp}


def is_model_inventory(value: object) -> TypeIs[ModelInventory]:  # noqa: PLR0911, PLR0912 - Each field needs an independent runtime proof.
    if not _has_keys(value, _INVENTORY_KEYS):
        return False
    if value.get("architecture") != "qwen35" or not is_sha256(value.get("chat_template_sha256")):
        return False
    context = value.get("context")
    hadamard = value.get("hadamard")
    if not is_context_metadata(context):
        return False
    if not is_hadamard_metadata(hadamard):
        return False
    if not is_draft_vocabulary(value.get("draft_vocabulary")):
        return False
    tensor_values = value.get("tensors")
    if not isinstance(tensor_values, list) or not tensor_values:
        return False
    if not all(is_tensor_entry(tensor) for tensor in tensor_values):
        return False
    tensors = cast("list[TensorEntry]", tensor_values)
    names = [tensor["name"] for tensor in tensors]
    if len(set(names)) != len(names):
        return False
    mtp_only = value.get("mtp_only_tensors")
    higher_precision = value.get("higher_precision_tensors")
    if not string_list(mtp_only) or not set(mtp_only) <= set(names):
        return False
    if not string_list(higher_precision) or not set(higher_precision) <= set(names):
        return False
    if {tensor["name"] for tensor in tensors if tensor["mtp_only"]} != set(mtp_only):
        return False
    if {tensor["name"] for tensor in tensors if tensor["higher_precision"]} != set(higher_precision):
        return False
    tied_output = value.get("tied_output")
    if not isinstance(tied_output, bool) or tied_output is not hadamard["tied_output"]:
        return False
    return matches_bonsai_fingerprint(value)


def is_runtime_pin(value: object) -> TypeIs[RuntimePin]:
    if not _has_keys(value, _RUNTIME_PIN_KEYS):
        return False
    return (
        _nonempty_string(value.get("repository"))
        and _nonempty_string(value.get("release"))
        and _git_commit(value.get("commit"))
    )


def is_runtime_pins(value: object) -> TypeIs[RuntimePins]:
    if not _has_keys(value, frozenset({"stock", "prism"})):
        return False
    stock = value.get("stock")
    prism = value.get("prism")
    if not is_runtime_pin(stock):
        return False
    if not is_runtime_pin(prism):
        return False
    return stock["repository"] == "ggml-org/llama.cpp" and prism["repository"] == "PrismML-Eng/llama.cpp"


def _bonsai_sampling_defaults(value: object) -> bool:
    return is_sampling_defaults(value) and value == {
        "temperature": 1.0,
        "top_k": 20,
        "top_p": 0.95,
        "min_p": 0.0,
    }


def _is_role_target(role: ModelRole, target: object) -> bool:
    if not is_target_identity(target):
        return False
    return (
        target["architecture"] == "bonsai25"
        and target["quantization"] == _MODEL_PACKINGS[role]
        and target["path_env"] == _MODEL_PATH_ENVS[role]
        and _bonsai_sampling_defaults(target["sampling_defaults"])
    )


def is_model_pin(value: object) -> TypeIs[ModelPin]:
    if not _has_keys(value, _MODEL_KEYS):
        return False
    size_bytes = value.get("size_bytes")
    return (
        value.get("repository") == _MODEL_REPOSITORY
        and _git_commit(value.get("revision"))
        and _nonempty_string(value.get("filename"))
        and nonnegative_int(size_bytes)
        and size_bytes != 0
        and is_target_identity(value.get("target"))
    )


def is_models(value: object) -> TypeIs[Models]:
    if not _has_keys(value, frozenset({"q2_0", "metal", "cuda"})):
        return False
    models: dict[ModelRole, ModelPin] = {}
    for role in _MODEL_PACKINGS:
        model = value.get(role)
        if not is_model_pin(model):
            return False
        models[role] = model
    if len({models[role]["revision"] for role in _MODEL_PACKINGS}) != 1:
        return False
    return all(
        models[role]["filename"] == _MODEL_FILENAMES[role] and _is_role_target(role, models[role]["target"])
        for role in _MODEL_PACKINGS
    )


def is_chat_message(value: object) -> TypeIs[ChatMessage]:
    return (
        _has_keys(value, _MESSAGE_KEYS)
        and value.get("role") in {"system", "user", "assistant", "tool"}
        and isinstance(value.get("content"), str)
    )


def is_tool_spec(value: object) -> TypeIs[ToolSpec]:
    return _has_keys(value, _TOOL_KEYS) and all(
        _nonempty_string(value.get(key)) for key in ("name", "description", "parameters_json")
    )


def is_wire_tool(value: object) -> TypeIs[WireTool]:
    if not _has_keys(value, frozenset({"type", "function"})) or value.get("type") != "function":
        return False
    function = value.get("function")
    return (
        _has_keys(function, frozenset({"name", "description", "parameters"}))
        and _nonempty_string(function.get("name"))
        and _nonempty_string(function.get("description"))
        and is_string_key_mapping(function.get("parameters"))
    )


def _wire_tool_matches_spec(spec: ToolSpec, wire: WireTool) -> bool:
    try:
        parameters = json.loads(spec["parameters_json"])
    except KeyError, TypeError, json.JSONDecodeError:
        return False
    return (
        isinstance(parameters, dict)
        and is_string_key_mapping(parameters)
        and wire["function"]["name"] == spec["name"]
        and wire["function"]["description"] == spec["description"]
        and wire["function"]["parameters"] == parameters
    )


def _render_matches_prompt(
    render: object, messages: list[ChatMessage], tools: list[ToolSpec], kwargs: dict[str, str]
) -> bool:
    if not is_render_request(render) or render["payload"]["messages"] != messages:
        return False
    render_tools = render["payload"]["tools"]
    return (
        len(render_tools) == len(tools)
        and all(_wire_tool_matches_spec(spec, wire) for spec, wire in zip(tools, render_tools, strict=True))
        and render["payload"]["chat_template_kwargs"] == kwargs
    )


def _string_mapping(value: object) -> TypeIs[dict[str, str]]:
    return is_string_key_mapping(value) and all(isinstance(item, str) for item in value.values())


def is_request_payload(value: object) -> TypeIs[RequestPayload]:
    if not _has_keys(value, _REQUEST_PAYLOAD_KEYS):
        return False
    if not _nonempty_string(value.get("prompt")):
        return False
    temperature = value.get("temperature")
    n_predict = value.get("n_predict")
    if not finite_number(temperature) or temperature < 0:
        return False
    if type(value.get("seed")) is not int or not nonnegative_int(n_predict) or n_predict == 0:
        return False
    if not nonnegative_int(value.get("n_probs")):
        return False
    return isinstance(value.get("cache_prompt"), bool) and isinstance(value.get("return_tokens"), bool)


def is_request_spec(value: object) -> TypeIs[RequestSpec]:
    return (
        _has_keys(value, _REQUEST_KEYS)
        and value.get("endpoint") == "/completion"
        and is_request_payload(value.get("payload"))
    )


def is_render_request(value: object) -> TypeIs[RenderRequest]:
    if not _has_keys(value, _REQUEST_KEYS) or value.get("endpoint") != "/apply-template":
        return False
    payload = value.get("payload")
    if not _has_keys(payload, frozenset({"chat_template_kwargs", "messages", "tools"})):
        return False
    messages = payload.get("messages")
    tools = payload.get("tools")
    return (
        isinstance(messages, list)
        and bool(messages)
        and all(is_chat_message(message) for message in messages)
        and isinstance(tools, list)
        and all(is_wire_tool(tool) for tool in tools)
        and _string_mapping(payload.get("chat_template_kwargs"))
    )


def is_reference_run(value: object) -> TypeIs[ReferenceRun]:  # noqa: C901, PLR0911, PLR0912 - Runtime proof spans independent fields.
    if not _has_keys(value, _RUN_KEYS):
        return False
    if not _nonempty_string(value.get("id")):
        return False
    if (
        value.get("runtime") not in {"stock", "prism"}
        or value.get("model") not in _MODEL_PACKINGS
        or value.get("packing") not in {"Q2_0", "PQ2_0", "PTQ1_0"}
        or value.get("mtp") not in {"auto", "on", "off"}
        or value.get("device") not in {"cpu", "cuda", "metal"}
        or not isinstance(value.get("oracle"), bool)
    ):
        return False
    packing_roles = {packing: role for role, packing in _MODEL_PACKINGS.items()}
    if packing_roles.get(value.get("packing")) != value.get("model"):
        return False
    if type(value.get("seed")) is not int:
        return False
    temperature = value.get("temperature")
    if not finite_number(temperature) or temperature < 0:
        return False
    max_tokens = value.get("max_tokens")
    if not nonnegative_int(max_tokens) or max_tokens == 0:
        return False
    token_ids = value.get("token_ids")
    if not _int_list(token_ids) or not token_ids or not all(token >= 0 for token in token_ids):
        return False
    logprobs = value.get("selected_logprobs")
    selected_ids = value.get("selected_token_ids")
    if not _float_list(logprobs) or not logprobs or not _int_list(selected_ids):
        return False
    if len(logprobs) != len(selected_ids) or len(set(selected_ids)) != len(selected_ids):
        return False
    if any(token < 0 for token in selected_ids):
        return False
    position = value.get("selected_position")
    if not nonnegative_int(position) or position >= len(token_ids):
        return False
    selected_logits = value.get("selected_logits")
    if selected_logits is not None and (not _float_list(selected_logits) or len(selected_logits) != len(selected_ids)):
        return False
    for key in ("prefill_tokens_per_second", "decode_tokens_per_second"):
        rate = value.get(key)
        if not finite_number(rate) or rate < 0:
            return False
    offered = value.get("mtp_drafts_offered")
    accepted = value.get("mtp_drafts_accepted")
    if not nonnegative_int(offered) or not nonnegative_int(accepted) or accepted > offered:
        return False
    if not _nonempty_string(value.get("server_command")) or not is_request_spec(value.get("request")):
        return False
    if value.get("mtp") == "off":
        return offered == 0 and accepted == 0
    if value.get("oracle"):
        return offered > 0 and accepted > 0
    return True


def is_prompt_spec(value: object) -> TypeIs[PromptSpec]:  # noqa: PLR0911 - Each field needs an independent runtime proof.
    if not _has_keys(value, _PROMPT_KEYS):
        return False
    if value.get("id") not in _PROMPT_IDS:
        return False
    messages = value.get("messages")
    if not isinstance(messages, list) or not messages or not all(is_chat_message(message) for message in messages):
        return False
    tools = value.get("tools")
    if not isinstance(tools, list) or not all(is_tool_spec(tool) for tool in tools):
        return False
    effort = value.get("reasoning_effort")
    if effort is not None and effort not in {"xhigh", "medium"}:
        return False
    kwargs = value.get("chat_template_kwargs")
    if not _string_mapping(kwargs):
        return False
    if effort is not None and kwargs.get("reasoning_effort") != effort:
        return False
    if effort is None and "reasoning_effort" in kwargs:
        return False
    render = value.get("render_request")
    if not _render_matches_prompt(render, cast("list[ChatMessage]", messages), cast("list[ToolSpec]", tools), kwargs):
        return False
    if not _nonempty_string(value.get("rendered")):
        return False
    token_ids = value.get("token_ids")
    if not _int_list(token_ids) or not token_ids or not all(token >= 0 for token in token_ids):
        return False
    runs = value.get("runs")
    return isinstance(runs, list) and bool(runs) and all(is_reference_run(run) for run in runs)


def is_tolerance_set(value: object) -> TypeIs[ToleranceSet]:
    if not _has_keys(value, _TOLERANCE_KEYS):
        return False
    for key in ("max_abs_logprob_delta", "max_rel_logprob_delta"):
        tolerance = value.get(key)
        if not finite_number(tolerance) or tolerance < 0:
            return False
    mismatches = value.get("max_token_mismatches")
    blocked = value.get("blocked_reason")
    if mismatches is not None and (not nonnegative_int(mismatches) or blocked is not None):
        return False
    if mismatches is None and not _nonempty_string(blocked):
        return False
    return _nonempty_string(value.get("rationale"))


def is_numerical_tolerances(value: object) -> TypeIs[NumericalTolerances]:
    return (
        _has_keys(value, frozenset({"stock_vs_prism_q2_0", "q2_0_vs_default_packing", "conclusion"}))
        and is_tolerance_set(value.get("stock_vs_prism_q2_0"))
        and is_tolerance_set(value.get("q2_0_vs_default_packing"))
        and _nonempty_string(value.get("conclusion"))
    )


def _delta_matches(a: list[float], b: list[float]) -> bool:
    return all(abs(left - right) <= 1e-9 for left, right in zip(a, b, strict=True))


def is_packing_delta(value: object) -> TypeIs[PackingDelta]:  # noqa: C901, PLR0911, PLR0912 - Independent comparison fields.
    if not _has_keys(value, _PACKING_DELTA_KEYS):
        return False
    if value.get("kind") not in {"packing", "runtime"}:
        return False
    if value.get("packing") not in {"Q2_0", "PQ2_0", "PTQ1_0"} or value.get("prompt") not in _PROMPT_IDS:
        return False
    if value.get("position") != 0:
        return False
    common = value.get("common_token_ids")
    baseline = value.get("baseline_logprobs")
    candidate = value.get("candidate_logprobs")
    if not _int_list(common) or not common or len(set(common)) != len(common):
        return False
    if (
        not _float_list(baseline)
        or not _float_list(candidate)
        or len(baseline) != len(common)
        or len(candidate) != len(common)
    ):
        return False
    if any(token < 0 for token in common):
        return False
    deltas = [abs(left - right) for left, right in zip(baseline, candidate, strict=True)]
    max_abs = value.get("max_abs_logprob_delta")
    mean_abs = value.get("mean_abs_logprob_delta")
    if not finite_number(max_abs) or abs(max_abs - max(deltas)) > 1e-9:
        return False
    if not finite_number(mean_abs) or abs(mean_abs - sum(deltas) / len(deltas)) > 1e-9:
        return False
    baseline_ids = value.get("baseline_token_ids")
    candidate_ids = value.get("candidate_token_ids")
    if not _int_list(baseline_ids) or not baseline_ids or any(token < 0 for token in baseline_ids):
        return False
    if not _int_list(candidate_ids) or any(token < 0 for token in candidate_ids):
        return False
    baseline_text = value.get("baseline_text")
    candidate_text = value.get("candidate_text")
    if not isinstance(baseline_text, str) or not isinstance(candidate_text, str):
        return False
    mismatches = value.get("token_mismatches")
    if not nonnegative_int(mismatches):
        return False
    comparison = value.get("token_comparison")
    if comparison == "token_ids":
        if len(candidate_ids) != len(baseline_ids):
            return False
        observed = sum(1 for left, right in zip(baseline_ids, candidate_ids, strict=True) if left != right)
    elif comparison == "text":
        if candidate_ids or not baseline_text or baseline_text != candidate_text:
            return False
        observed = 0
    else:
        return False
    capture_backend = value.get("capture_backend")
    if capture_backend not in {"cpu", "cuda", "metal"}:
        return False
    return mismatches == observed and _nonempty_string(value.get("expected_variation"))


def is_packing_comparison(value: object) -> TypeIs[PackingComparison]:
    if not _has_keys(value, frozenset({"baseline", "comparisons", "equivalent", "conclusion"})):
        return False
    if value.get("baseline") != "Q2_0" or not isinstance(value.get("equivalent"), bool):
        return False
    comparison_values = value.get("comparisons")
    if not isinstance(comparison_values, list) or not all(is_packing_delta(delta) for delta in comparison_values):
        return False
    comparisons = cast("list[PackingDelta]", comparison_values)
    packings = {delta["packing"] for delta in comparisons}
    return packings == {"PQ2_0", "PTQ1_0"} and _nonempty_string(value.get("conclusion"))


def is_runtime_comparison(value: object) -> TypeIs[RuntimeComparison]:
    if not _has_keys(value, _RUNTIME_COMPARISON_KEYS) or value.get("baseline") != "prism_q2_0":
        return False
    if not isinstance(value.get("equivalent"), bool) or not _nonempty_string(value.get("conclusion")):
        return False
    comparison_values = value.get("comparisons")
    return (
        isinstance(comparison_values, list)
        and bool(comparison_values)
        and all(is_packing_delta(delta) and delta["kind"] == "runtime" for delta in comparison_values)
    )


def _flag_value(value: object) -> bool:
    return isinstance(value, bool) or (type(value) is int and value >= 0)


def is_cuda_build_flags(value: object) -> TypeIs[CudaBuildFlags]:
    if not _has_keys(value, _CUDA_FLAG_KEYS):
        return False
    if not isinstance(value.get("GGML_CUDA"), bool) or not _nonempty_string(value.get("GGML_CUDA_CCCL_VERSION")):
        return False
    return all(_flag_value(value.get(key)) for key in _CUDA_FLAG_KEYS - {"GGML_CUDA", "GGML_CUDA_CCCL_VERSION"})


def is_metal_build_flags(value: object) -> TypeIs[MetalBuildFlags]:
    if not _has_keys(value, _METAL_FLAG_KEYS):
        return False
    if not _flag_value(value.get("GGML_METAL_PQ2_COEF")) or not _flag_value(value.get("LLAMA_MTP_PREFILL_LEAN")):
        return False
    rows = value.get("GGML_METAL_SSM_CONV_ROWS")
    return nonnegative_int(rows) and rows > 0


def _is_build_common(value: Mapping[str, object], backend: Backend, runtime: RuntimeName) -> bool:
    return (
        value.get("backend") == backend
        and value.get("runtime") == runtime
        and _git_commit(value.get("commit"))
        and string_list(value.get("cmake_flags"))
        and bool(value.get("cmake_flags"))
        and _nonempty_string(value.get("compiler"))
        and isinstance(value.get("executed"), bool)
    )


def is_stock_cuda_build(value: object) -> TypeIs[StockCudaBuildIdentity]:
    return (
        _has_keys(value, _STOCK_BUILD_KEYS)
        and _is_build_common(value, "cuda", "stock")
        and _nonempty_string(value.get("cccl_version"))
    )


def is_prism_cuda_build(value: object) -> TypeIs[PrismCudaBuildIdentity]:
    if not _has_keys(value, _PRISM_CUDA_BUILD_KEYS) or not _is_build_common(value, "cuda", "prism"):
        return False
    flags = value.get("flags")
    if value.get("cccl_version") != "v3.4.3" or not is_cuda_build_flags(flags):
        return False
    if flags["GGML_CUDA_CCCL_VERSION"] != "v3.4.3":
        return False
    cmake_flags = value.get("cmake_flags")
    return string_list(cmake_flags) and "-DGGML_CUDA_CCCL_VERSION=v3.4.3" in cmake_flags


def is_prism_metal_build(value: object) -> TypeIs[PrismMetalBuildIdentity]:
    return (
        _has_keys(value, _PRISM_METAL_BUILD_KEYS)
        and _is_build_common(value, "metal", "prism")
        and is_metal_build_flags(value.get("flags"))
    )


def is_executed_prism_cuda_build(value: object) -> TypeIs[PrismCudaBuildIdentity]:
    if not _has_keys(value, _EXECUTED_BUILD_KEYS) or not _is_build_common(value, "cuda", "prism"):
        return False
    if value.get("executed") is not True or not _nonempty_string(value.get("cccl_version")):
        return False
    flags = value.get("flags")
    return is_cuda_build_flags(flags) and flags["GGML_CUDA_CCCL_VERSION"] == value.get("cccl_version")


def is_build_identity(value: object) -> TypeIs[BuildIdentity]:
    return (
        _has_keys(value, frozenset({"executed_prism_cuda", "prism_cuda", "prism_metal", "stock_cuda"}))
        and is_stock_cuda_build(value.get("stock_cuda"))
        and is_prism_cuda_build(value.get("prism_cuda"))
        and is_prism_metal_build(value.get("prism_metal"))
        and is_executed_prism_cuda_build(value.get("executed_prism_cuda"))
    )


def is_backend_environment_entry(value: object) -> TypeIs[BackendEnvironmentEntry]:
    if not _has_keys(value, _BACKEND_ENVIRONMENT_KEYS):
        return False
    if value.get("backend") not in {"metal", "cuda"} or not isinstance(value.get("executed"), bool):
        return False
    if not all(_nonempty_string(value.get(key)) for key in ("hardware", "os", "driver", "toolkit", "notes")):
        return False
    if value.get("executed"):
        return all(value.get(key) not in {"not measured", "not available"} for key in ("hardware", "driver", "toolkit"))
    return True


def is_backend_environment(value: object) -> TypeIs[BackendEnvironment]:
    if not _has_keys(value, frozenset({"cuda", "metal"})):
        return False
    cuda = value.get("cuda")
    metal = value.get("metal")
    return (
        is_backend_environment_entry(cuda)
        and is_backend_environment_entry(metal)
        and cuda["backend"] == "cuda"
        and metal["backend"] == "metal"
    )


def is_run_matrix_cell(value: object) -> TypeIs[RunMatrixCell]:  # noqa: PLR0911 - One return per status branch.
    if not _has_keys(value, _MATRIX_CELL_KEYS):
        return False
    if (
        value.get("runtime") not in {"stock", "prism"}
        or value.get("model") not in _MODEL_PACKINGS
        or value.get("backend") not in {"cuda", "metal"}
        or value.get("mtp") not in {"auto", "on", "off"}
        or value.get("status") not in {"captured", "partial", "blocked", "not-applicable"}
    ):
        return False
    for key in ("run_ids", "prompts_captured", "missing_prompts"):
        if not string_list(value.get(key)):
            return False
    if not _nonempty_string(value.get("evidence")):
        return False
    blocked = value.get("blocked_reason")
    if blocked is not None and not _nonempty_string(blocked):
        return False
    status = value.get("status")
    if status == "captured":
        return bool(value.get("run_ids")) and blocked is None
    if status in {"partial", "blocked"}:
        return bool(blocked)
    return not value.get("run_ids") and blocked is not None


def is_run_matrix(value: object) -> TypeIs[RunMatrix]:
    if not _has_keys(value, _RUN_MATRIX_KEYS) or not isinstance(value.get("complete"), bool):
        return False
    cells = value.get("cells")
    if not isinstance(cells, list) or not cells or not all(is_run_matrix_cell(cell) for cell in cells):
        return False
    statuses = [cell["status"] for cell in cast("list[RunMatrixCell]", cells)]
    counts = {
        "captured_cells": statuses.count("captured"),
        "partial_cells": statuses.count("partial"),
        "blocked_cells": statuses.count("blocked"),
        "not_applicable_cells": statuses.count("not-applicable"),
    }
    if any(value.get(key) != count for key, count in counts.items()):
        return False
    return value.get("complete") is (counts["partial_cells"] == 0 and counts["blocked_cells"] == 0)


def is_reference_acceptance(value: object) -> TypeIs[ReferenceAcceptance]:  # noqa: PLR0911 - One return per acceptance branch.
    if not _has_keys(value, _ACCEPTANCE_KEYS) or value.get("model_hashes_match") is not True:
        return False
    complete = value.get("complete")
    matrix_complete = value.get("matrix_complete")
    if not isinstance(complete, bool) or not isinstance(matrix_complete, bool):
        return False
    required_prompts = value.get("required_prompts")
    if not isinstance(required_prompts, list) or not required_prompts:
        return False
    if not all(prompt in _PROMPT_IDS for prompt in required_prompts) or len(set(required_prompts)) != len(
        required_prompts
    ):
        return False
    commands = value.get("commands")
    if not string_list(commands) or not commands or not all(commands):
        return False
    blocked = value.get("blocked_gates")
    if not string_list(blocked):
        return False
    if complete:
        return matrix_complete and not blocked
    return True
