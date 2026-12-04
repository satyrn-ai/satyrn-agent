"""Typed loading and validation for the Bonsai 2.5 reference contract."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Literal, TypeIs, cast

from ds4py._json import is_string_key_mapping
from typing_extensions import TypedDict

from tests.e2e.corpus import (
    CorpusCase,
    SamplingDefaults,
    TargetIdentity,
    finite_number,
    is_corpus_case,
    is_sampling_defaults,
    is_sha256,
    is_target_identity,
    nonnegative_int,
    optional_int,
    probability,
    string_list,
)

__all__ = [
    "CorpusCase",
    "SamplingDefaults",
    "TargetIdentity",
    "finite_number",
    "is_bonsai_corpus",
    "is_reference",
    "load_bonsai_corpus",
    "load_reference",
    "matches_bonsai_fingerprint",
    "nonnegative_int",
    "optional_int",
    "probability",
    "string_list",
]

REFERENCE_PATH = Path(__file__).with_name("reference.json")
CORPUS_PATH = Path(__file__).with_name("corpus.json")

type Backend = Literal["metal", "cuda"]
type BuildName = Literal["stock_cuda", "prism_cuda", "prism_metal", "executed_prism_cuda"]
type Device = Literal["cpu", "cuda", "metal"]
type MetadataKind = Literal["bool", "int", "float", "string", "int-list", "string-list", "float-list"]
type MTPMode = Literal["auto", "on", "off"]
type ModelRole = Literal["q2_0", "metal", "cuda"]
type Packing = Literal["Q2_0", "PQ2_0", "PTQ1_0"]
type PromptID = Literal["ordinary", "xhigh", "medium", "native-tool", "multi-turn"]
type RuntimeName = Literal["stock", "prism"]
type TransformKind = Literal["hadamard", "sign"]
type TransformDirection = Literal["forward", "inverse"]

_PROMPT_IDS = frozenset[PromptID](("ordinary", "xhigh", "medium", "native-tool", "multi-turn"))
_MODEL_REPOSITORY = "prism-ml/Ternary-Bonsai-2.5-27B-GGUF"
_MODEL_FILENAMES: dict[ModelRole, str] = {
    "q2_0": "Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf",
    "metal": "Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf",
    "cuda": "Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf",
}
_MODEL_PACKINGS: dict[ModelRole, Packing] = {"q2_0": "Q2_0", "metal": "PQ2_0", "cuda": "PTQ1_0"}
_MODEL_PATH_ENVS: dict[ModelRole, str] = {
    "q2_0": "BONSAI25_Q2_0",
    "metal": "BONSAI25_PQ2_0_MTP",
    "cuda": "BONSAI25_PTQ1_0_MTP",
}
_QWEN35_CONTEXT_KEYS = frozenset(
    {
        "attention_head_count",
        "attention_head_count_kv",
        "attention_key_length",
        "attention_value_length",
        "block_count",
        "context_length",
        "embedding_length",
        "feed_forward_length",
        "full_attention_interval",
        "layer_norm_rms_epsilon",
        "nextn_predict_layers",
        "rope_dimension_count",
        "rope_dimension_sections",
        "rope_freq_base",
        "ssm_conv_kernel",
        "ssm_group_count",
        "ssm_inner_size",
        "ssm_state_size",
        "ssm_time_step_rank",
    }
)
_HADAMARD_KEYS = frozenset(
    {
        "axis",
        "block_size",
        "gdn_v_grouped",
        "inverse_weight_names",
        "sign_mode",
        "sign_values",
        "sign_widths",
        "tied_output",
        "transform",
        "version",
        "weight_names",
    }
)
_TENSOR_KEYS = frozenset({"dtype", "higher_precision", "mtp_only", "name", "shape", "transform"})
_TRANSFORM_KEYS = frozenset({"block_size", "direction", "kind", "sign_tensor"})
_METADATA_KEYS = frozenset({"key", "value", "value_type"})
_FINGERPRINT_KEYS = frozenset(
    {"architecture", "mtp_independent", "required_metadata", "required_mtp_tensors", "required_tensors", "variant"}
)
_DRAFT_VOCABULARY_KEYS = frozenset({"mapping", "shared_with_target", "size"})
_INVENTORY_KEYS = frozenset(
    {
        "architecture",
        "chat_template_sha256",
        "context",
        "draft_vocabulary",
        "fingerprint",
        "hadamard",
        "higher_precision_tensors",
        "mtp_only_tensors",
        "tensors",
        "tied_output",
    }
)
_MODEL_KEYS = frozenset({"filename", "repository", "revision", "size_bytes", "target"})
_RUNTIME_PIN_KEYS = frozenset({"commit", "release", "repository"})
_MESSAGE_KEYS = frozenset({"content", "role"})
_TOOL_KEYS = frozenset({"description", "name", "parameters_json"})
_PROMPT_KEYS = frozenset(
    {
        "chat_template_kwargs",
        "id",
        "messages",
        "reasoning_effort",
        "render_request",
        "rendered",
        "runs",
        "token_ids",
        "tools",
    }
)
_RUN_KEYS = frozenset(
    {
        "decode_tokens_per_second",
        "device",
        "id",
        "max_tokens",
        "model",
        "mtp",
        "mtp_drafts_accepted",
        "mtp_drafts_offered",
        "oracle",
        "packing",
        "prefill_tokens_per_second",
        "request",
        "runtime",
        "seed",
        "selected_logits",
        "selected_logprobs",
        "selected_position",
        "selected_token_ids",
        "server_command",
        "temperature",
        "token_ids",
    }
)
_TOLERANCE_KEYS = frozenset(
    {"blocked_reason", "max_abs_logprob_delta", "max_rel_logprob_delta", "max_token_mismatches", "rationale"}
)
_PACKING_DELTA_KEYS = frozenset(
    {
        "baseline_logprobs",
        "baseline_text",
        "baseline_token_ids",
        "candidate_logprobs",
        "candidate_text",
        "candidate_token_ids",
        "capture_backend",
        "common_token_ids",
        "expected_variation",
        "kind",
        "max_abs_logprob_delta",
        "mean_abs_logprob_delta",
        "packing",
        "position",
        "prompt",
        "token_comparison",
        "token_mismatches",
    }
)
_REQUEST_KEYS = frozenset({"endpoint", "payload"})
_REQUEST_PAYLOAD_KEYS = frozenset(
    {"cache_prompt", "n_predict", "n_probs", "prompt", "return_tokens", "seed", "temperature"}
)
_REQUIRED_TENSOR_KEYS = frozenset({"dtype", "name", "shape", "transform"})
_MATRIX_CELL_KEYS = frozenset(
    {
        "backend",
        "blocked_reason",
        "evidence",
        "missing_prompts",
        "model",
        "mtp",
        "prompts_captured",
        "run_ids",
        "runtime",
        "status",
    }
)
_RUN_MATRIX_KEYS = frozenset(
    {"blocked_cells", "captured_cells", "cells", "complete", "not_applicable_cells", "partial_cells"}
)
_RUNTIME_COMPARISON_KEYS = frozenset({"baseline", "comparisons", "conclusion", "equivalent"})
_CUDA_FLAG_KEYS = frozenset(
    {
        "GGML_CUDA",
        "GGML_CUDA_ARN_PRE",
        "GGML_CUDA_CCCL_VERSION",
        "GGML_CUDA_FWHT_MMQ",
        "GGML_CUDA_FWHT_MMQ_GLU",
        "GGML_CUDA_GDN_L8P",
        "GGML_CUDA_PTQ1_J128",
        "LLAMA_MTP_PREFILL_LEAN",
    }
)
_METAL_FLAG_KEYS = frozenset({"GGML_METAL_PQ2_COEF", "GGML_METAL_SSM_CONV_ROWS", "LLAMA_MTP_PREFILL_LEAN"})
_STOCK_BUILD_KEYS = frozenset({"backend", "cccl_version", "cmake_flags", "commit", "compiler", "executed", "runtime"})
_PRISM_CUDA_BUILD_KEYS = _STOCK_BUILD_KEYS | {"flags"}
_PRISM_METAL_BUILD_KEYS = frozenset({"backend", "cmake_flags", "commit", "compiler", "executed", "flags", "runtime"})
_EXECUTED_BUILD_KEYS = _PRISM_CUDA_BUILD_KEYS
_BACKEND_ENVIRONMENT_KEYS = frozenset({"backend", "driver", "executed", "hardware", "notes", "os", "toolkit"})
_ACCEPTANCE_KEYS = frozenset(
    {"blocked_gates", "commands", "complete", "matrix_complete", "model_hashes_match", "required_prompts"}
)


# --- Reference document types -------------------------------------------------


class MetadataEntry(TypedDict, closed=True):
    key: str
    value_type: MetadataKind
    value: bool | int | float | str | list[int] | list[str] | list[float]


class ContextMetadata(TypedDict, closed=True):
    block_count: int
    nextn_predict_layers: int
    context_length: int
    embedding_length: int
    feed_forward_length: int
    attention_head_count: int
    attention_head_count_kv: int
    attention_key_length: int
    attention_value_length: int
    rope_dimension_sections: list[int]
    rope_freq_base: float
    rope_dimension_count: int
    ssm_conv_kernel: int
    ssm_state_size: int
    ssm_group_count: int
    ssm_time_step_rank: int
    ssm_inner_size: int
    full_attention_interval: int
    layer_norm_rms_epsilon: float


class HadamardMetadata(TypedDict, closed=True):
    version: int
    block_size: int
    transform: str
    axis: str
    sign_mode: str
    sign_widths: list[int]
    sign_values: list[int]
    weight_names: list[str]
    inverse_weight_names: list[str]
    gdn_v_grouped: bool
    tied_output: bool


class DraftVocabulary(TypedDict, closed=True):
    shared_with_target: bool
    size: int
    mapping: str | None


class Transform(TypedDict, closed=True):
    kind: TransformKind
    direction: TransformDirection
    block_size: int
    sign_tensor: str | None


class TensorEntry(TypedDict, closed=True):
    name: str
    shape: list[int]
    dtype: str
    transform: Transform | None
    mtp_only: bool
    higher_precision: bool


class RequiredTensor(TypedDict, closed=True):
    name: str
    shape: list[int]
    dtype: str
    transform: Transform | None


class Fingerprint(TypedDict, closed=True):
    architecture: str
    variant: Literal["bonsai25"]
    required_metadata: list[MetadataEntry]
    required_tensors: list[RequiredTensor]
    required_mtp_tensors: list[RequiredTensor]
    mtp_independent: bool


class ModelInventory(TypedDict, closed=True):
    architecture: str
    context: ContextMetadata
    chat_template_sha256: str
    hadamard: HadamardMetadata
    tensors: list[TensorEntry]
    mtp_only_tensors: list[str]
    higher_precision_tensors: list[str]
    tied_output: bool
    draft_vocabulary: DraftVocabulary
    fingerprint: Fingerprint


class TensorInventories(TypedDict, closed=True):
    q2_0: ModelInventory
    metal: ModelInventory
    cuda: ModelInventory


class RuntimePin(TypedDict, closed=True):
    repository: str
    release: str
    commit: str


class RuntimePins(TypedDict, closed=True):
    stock: RuntimePin
    prism: RuntimePin


class ModelPin(TypedDict, closed=True):
    repository: str
    revision: str
    filename: str
    size_bytes: int
    target: TargetIdentity


class Models(TypedDict, closed=True):
    q2_0: ModelPin
    metal: ModelPin
    cuda: ModelPin


class ChatMessage(TypedDict, closed=True):
    role: Literal["system", "user", "assistant", "tool"]
    content: str


class ToolSpec(TypedDict, closed=True):
    name: str
    description: str
    parameters_json: str


class ToolFunction(TypedDict, closed=True):
    name: str
    description: str
    parameters: dict[str, object]


class WireTool(TypedDict, closed=True):
    type: Literal["function"]
    function: ToolFunction


class RequestPayload(TypedDict, closed=True):
    prompt: str
    temperature: float
    seed: int
    n_predict: int
    n_probs: int
    cache_prompt: bool
    return_tokens: bool


class RequestSpec(TypedDict, closed=True):
    endpoint: Literal["/completion"]
    payload: RequestPayload


class RenderPayload(TypedDict, closed=True):
    messages: list[ChatMessage]
    tools: list[WireTool]
    chat_template_kwargs: dict[str, str]


class RenderRequest(TypedDict, closed=True):
    endpoint: Literal["/apply-template"]
    payload: RenderPayload


class ReferenceRun(TypedDict, closed=True):
    id: str
    runtime: RuntimeName
    model: ModelRole
    packing: Packing
    mtp: MTPMode
    device: Device
    oracle: bool
    seed: int
    temperature: float
    max_tokens: int
    token_ids: list[int]
    selected_logits: list[float] | None
    selected_logprobs: list[float]
    selected_token_ids: list[int]
    selected_position: int
    prefill_tokens_per_second: float
    decode_tokens_per_second: float
    mtp_drafts_offered: int
    mtp_drafts_accepted: int
    server_command: str
    request: RequestSpec


class PromptSpec(TypedDict, closed=True):
    id: PromptID
    messages: list[ChatMessage]
    tools: list[ToolSpec]
    reasoning_effort: Literal["xhigh", "medium"] | None
    chat_template_kwargs: dict[str, str]
    render_request: RenderRequest
    rendered: str
    token_ids: list[int]
    runs: list[ReferenceRun]


class PackingDelta(TypedDict, closed=True):
    kind: Literal["packing", "runtime"]
    packing: Packing
    prompt: str
    position: int
    common_token_ids: list[int]
    baseline_logprobs: list[float]
    candidate_logprobs: list[float]
    max_abs_logprob_delta: float
    mean_abs_logprob_delta: float
    baseline_token_ids: list[int]
    candidate_token_ids: list[int]
    baseline_text: str
    candidate_text: str
    token_comparison: Literal["token_ids", "text"]
    token_mismatches: int
    capture_backend: Device
    expected_variation: str


class PackingComparison(TypedDict, closed=True):
    baseline: Literal["Q2_0"]
    comparisons: list[PackingDelta]
    equivalent: bool
    conclusion: str


class ToleranceSet(TypedDict, closed=True):
    max_abs_logprob_delta: float
    max_rel_logprob_delta: float
    max_token_mismatches: int | None
    blocked_reason: str | None
    rationale: str


class NumericalTolerances(TypedDict, closed=True):
    stock_vs_prism_q2_0: ToleranceSet
    q2_0_vs_default_packing: ToleranceSet
    conclusion: str


class CudaBuildFlags(TypedDict, closed=True):
    GGML_CUDA: bool
    GGML_CUDA_CCCL_VERSION: str
    GGML_CUDA_PTQ1_J128: bool | int
    GGML_CUDA_GDN_L8P: bool | int
    GGML_CUDA_FWHT_MMQ: bool | int
    GGML_CUDA_FWHT_MMQ_GLU: bool | int
    GGML_CUDA_ARN_PRE: bool | int
    LLAMA_MTP_PREFILL_LEAN: bool | int


class MetalBuildFlags(TypedDict, closed=True):
    GGML_METAL_PQ2_COEF: bool | int
    LLAMA_MTP_PREFILL_LEAN: bool | int
    GGML_METAL_SSM_CONV_ROWS: int


class StockCudaBuildIdentity(TypedDict, closed=True):
    runtime: Literal["stock"]
    backend: Literal["cuda"]
    commit: str
    cmake_flags: list[str]
    compiler: str
    cccl_version: str
    executed: bool


class PrismCudaBuildIdentity(TypedDict, closed=True):
    runtime: Literal["prism"]
    backend: Literal["cuda"]
    commit: str
    cmake_flags: list[str]
    compiler: str
    cccl_version: str
    flags: CudaBuildFlags
    executed: bool


class PrismMetalBuildIdentity(TypedDict, closed=True):
    runtime: Literal["prism"]
    backend: Literal["metal"]
    commit: str
    cmake_flags: list[str]
    compiler: str
    flags: MetalBuildFlags
    executed: bool


class BuildIdentity(TypedDict, closed=True):
    stock_cuda: StockCudaBuildIdentity
    prism_cuda: PrismCudaBuildIdentity
    prism_metal: PrismMetalBuildIdentity
    executed_prism_cuda: PrismCudaBuildIdentity


class BackendEnvironmentEntry(TypedDict, closed=True):
    backend: Backend
    hardware: str
    os: str
    driver: str
    toolkit: str
    executed: bool
    notes: str


class BackendEnvironment(TypedDict, closed=True):
    cuda: BackendEnvironmentEntry
    metal: BackendEnvironmentEntry


class RunMatrixCell(TypedDict, closed=True):
    runtime: RuntimeName
    model: ModelRole
    backend: Backend
    mtp: MTPMode
    status: Literal["captured", "partial", "blocked", "not-applicable"]
    run_ids: list[str]
    prompts_captured: list[str]
    missing_prompts: list[str]
    evidence: str
    blocked_reason: str | None


class RunMatrix(TypedDict, closed=True):
    complete: bool
    captured_cells: int
    partial_cells: int
    blocked_cells: int
    not_applicable_cells: int
    cells: list[RunMatrixCell]


class RuntimeComparison(TypedDict, closed=True):
    baseline: Literal["prism_q2_0"]
    comparisons: list[PackingDelta]
    equivalent: bool
    conclusion: str


class ReferenceAcceptance(TypedDict, closed=True):
    complete: bool
    matrix_complete: bool
    model_hashes_match: bool
    required_prompts: list[PromptID]
    commands: list[str]
    blocked_gates: list[str]


class ChatTemplate(TypedDict, closed=True):
    sha256: str
    text: str


class Reference(TypedDict, closed=True):
    format_version: int
    runtime_pins: RuntimePins
    models: Models
    chat_template: ChatTemplate
    tensor_inventory: TensorInventories
    run_matrix: RunMatrix
    prompts: list[PromptSpec]
    packing_comparison: PackingComparison
    runtime_comparison: RuntimeComparison
    numerical_tolerances: NumericalTolerances
    build_identity: BuildIdentity
    backend_environment: BackendEnvironment
    reference_acceptance: ReferenceAcceptance


# --- Live corpus document types -----------------------------------------------


class BonsaiCorpusTargets(TypedDict, closed=True):
    metal: TargetIdentity
    cuda: TargetIdentity


class BonsaiCorpus(TypedDict, closed=True):
    format_version: int
    targets: BonsaiCorpusTargets
    cases: list[CorpusCase]


# --- Reference contract validators --------------------------------------------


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


def _run_index(prompts: list[PromptSpec]) -> dict[str, ReferenceRun]:
    return {run["id"]: run for prompt in prompts for run in prompt["runs"]}


def _observed_delta(comparisons: list[PackingDelta]) -> tuple[float, float, int]:
    max_abs = max(record["max_abs_logprob_delta"] for record in comparisons)
    max_rel = max(
        abs(record["baseline_logprobs"][0] - record["candidate_logprobs"][0]) / abs(record["baseline_logprobs"][0])
        for record in comparisons
    )
    mismatches = max(record["token_mismatches"] for record in comparisons)
    return max_abs, max_rel, mismatches


def _tolerance_covers(tolerance: ToleranceSet, observed: tuple[float, float, int]) -> bool:
    max_abs, max_rel, mismatches = observed
    if max_abs > tolerance["max_abs_logprob_delta"] or max_rel > tolerance["max_rel_logprob_delta"]:
        return False
    allowed = tolerance["max_token_mismatches"]
    return allowed is None or mismatches <= allowed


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


def is_reference(value: object) -> TypeIs[Reference]:  # noqa: C901, PLR0911, PLR0912 - Contract proof spans independent sections.
    if not _has_keys(value, frozenset(Reference.__annotations__)):
        return False
    if value.get("format_version") != 2:
        return False
    runtime_pins_value = value.get("runtime_pins")
    models_value = value.get("models")
    if not is_runtime_pins(runtime_pins_value):
        return False
    if not is_models(models_value):
        return False
    template = value.get("chat_template")
    if not _has_keys(template, frozenset({"sha256", "text"})):
        return False
    text = template.get("text")
    digest = template.get("sha256")
    if not is_sha256(digest) or not _nonempty_string(text):
        return False
    if hashlib.sha256(text.encode()).hexdigest() != digest:
        return False
    inventory = value.get("tensor_inventory")
    if not _has_keys(inventory, frozenset({"q2_0", "metal", "cuda"})):
        return False
    for role in _MODEL_PACKINGS:
        model_inventory = inventory.get(role)
        if not is_model_inventory(model_inventory):
            return False
        if model_inventory["chat_template_sha256"] != template["sha256"]:
            return False
    matrix = value.get("run_matrix")
    if not is_run_matrix(matrix):
        return False
    prompt_values = value.get("prompts")
    if not isinstance(prompt_values, list) or not all(is_prompt_spec(prompt) for prompt in prompt_values):
        return False
    prompts = cast("list[PromptSpec]", prompt_values)
    prompt_ids = [prompt["id"] for prompt in prompts]
    if set(prompt_ids) != _PROMPT_IDS or len(prompt_ids) != len(_PROMPT_IDS):
        return False
    runs = _run_index(prompts)
    runs_by_prompt: dict[str, list[ReferenceRun]] = {prompt["id"]: prompt["runs"] for prompt in prompts}
    if len(runs) != sum(len(prompt["runs"]) for prompt in prompts):
        return False
    for prompt in prompts:
        if not all(run["request"]["payload"]["prompt"] == prompt["rendered"] for run in prompt["runs"]):
            return False
        if not any(run["oracle"] for run in prompt["runs"]):
            return False
        if not all(run["selected_logits"] is None for run in prompt["runs"]):
            return False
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
        if cell["backend"] != expected_backend:
            return False
        matching = {
            run["id"]
            for run in runs.values()
            if run["runtime"] == cell["runtime"] and run["model"] == cell["model"] and run["mtp"] == cell["mtp"]
        }
        if cell["status"] == "captured":
            if set(cell["run_ids"]) != matching or set(cell["prompts_captured"]) != _PROMPT_IDS:
                return False
        elif cell["run_ids"]:
            return False
    packing = value.get("packing_comparison")
    if not is_packing_comparison(packing):
        return False
    comparisons = packing["comparisons"]
    if len(comparisons) != len(_PROMPT_IDS) * 3:
        return False
    for prompt_id in _PROMPT_IDS:
        records = [record for record in comparisons if record["prompt"] == prompt_id]
        if {(record["packing"], record["capture_backend"]) for record in records} != {
            ("PQ2_0", "cuda"),
            ("PQ2_0", "metal"),
            ("PTQ1_0", "cuda"),
        }:
            return False
        baseline_id = f"prism-q2_0-on-{prompt_id}"
        ptq_id = f"prism-cuda-on-{prompt_id}"
        if baseline_id not in runs or ptq_id not in runs:
            return False
        baseline_run = runs[baseline_id]
        ptq_run = runs[ptq_id]
        for record in records:
            if record["baseline_logprobs"] != baseline_run["selected_logprobs"]:
                return False
            if record["baseline_token_ids"] != baseline_run["token_ids"]:
                return False
            if record["packing"] == "PTQ1_0":
                if record["candidate_logprobs"] != ptq_run["selected_logprobs"]:
                    return False
                if record["candidate_token_ids"] != ptq_run["token_ids"]:
                    return False
            elif record["capture_backend"] == "cuda":
                if record["token_comparison"] != "text":
                    return False
            else:
                metal_id = f"prism-metal-off-{prompt_id}"
                if metal_id not in runs:
                    return False
                metal_run = runs[metal_id]
                if (
                    record["token_comparison"] != "token_ids"
                    or record["candidate_logprobs"] != metal_run["selected_logprobs"]
                    or record["candidate_token_ids"] != metal_run["token_ids"]
                    or record["common_token_ids"] != metal_run["selected_token_ids"]
                ):
                    return False
    runtime = value.get("runtime_comparison")
    if not is_runtime_comparison(runtime):
        return False
    if len(runtime["comparisons"]) != len(_PROMPT_IDS):
        return False
    for record in runtime["comparisons"]:
        baseline_id = f"prism-q2_0-on-{record['prompt']}"
        stock_id = f"stock-q2_0-on-{record['prompt']}"
        if baseline_id not in runs or stock_id not in runs:
            return False
        if record["baseline_logprobs"] != runs[baseline_id]["selected_logprobs"]:
            return False
        if record["candidate_logprobs"] != runs[stock_id]["selected_logprobs"]:
            return False
        if record["candidate_token_ids"] != runs[stock_id]["token_ids"]:
            return False
    tolerances = value.get("numerical_tolerances")
    if not is_numerical_tolerances(tolerances):
        return False
    if not _tolerance_covers(tolerances["stock_vs_prism_q2_0"], _observed_delta(runtime["comparisons"])):
        return False
    packing_tolerance = tolerances["q2_0_vs_default_packing"]
    if not _tolerance_covers(packing_tolerance, _observed_delta(comparisons)):
        return False
    if packing_tolerance["max_token_mismatches"] != 0 or packing["equivalent"] is not True:
        return False
    builds_value = value.get("build_identity")
    if not is_build_identity(builds_value):
        return False
    environment_value = value.get("backend_environment")
    if not is_backend_environment(environment_value):
        return False
    if builds_value["stock_cuda"]["commit"] != runtime_pins_value["stock"]["commit"]:
        return False
    for name in ("prism_cuda", "prism_metal", "executed_prism_cuda"):
        if builds_value[name]["commit"] != runtime_pins_value["prism"]["commit"]:
            return False
    if builds_value["executed_prism_cuda"]["executed"] is not True:
        return False
    if builds_value["prism_cuda"]["executed"] is not False:
        return False
    if environment_value["metal"]["executed"] is False and any(
        cell["backend"] == "metal" and cell["status"] != "blocked" for cell in cells
    ):
        return False
    for record in [*comparisons, *runtime["comparisons"]]:
        if not _capture_backend_is_executed(record["capture_backend"], builds_value, environment_value):
            return False
        if not _comparison_has_capture_identity(record, runs_by_prompt[record["prompt"]], runs):
            return False
    acceptance = value.get("reference_acceptance")
    if not is_reference_acceptance(acceptance):
        return False
    if acceptance["matrix_complete"] is not matrix["complete"]:
        return False
    if acceptance["complete"] is not (matrix["complete"] and not acceptance["blocked_gates"]):
        return False
    if acceptance["required_prompts"] != prompt_ids:
        return False
    gates = " ".join(acceptance["blocked_gates"])
    for gate in ("raw-selected-logits-unavailable", "prism-cccl-v3.4.3-testing-build"):
        if gate not in gates:
            return False
    for closed_gate in (
        "metal-live-reference",
        "pq2-mtp-off-token-ids",
        "pq2-mtp-on-run",
        "stock-q2_0-mtp-off-run",
        "prism-q2_0-mtp-off-run",
        "packing-token-equivalence",
    ):
        if closed_gate in gates:
            return False
    return True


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
