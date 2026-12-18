"""Closed document types and field sets for the Bonsai reference."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from typing_extensions import TypedDict

from tests.e2e.corpus import (
    CorpusCase,
    TargetIdentity,
)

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
_REQUIRED_BLOCKED_GATES = frozenset(
    {
        "raw-selected-logits-unavailable",
        "prism-ptq1_0-mtp-off-run",
        "prism-cccl-v3.4.3-testing-build",
        "consumer-cuda-profile",
    }
)
_CLOSED_METAL_GATES = frozenset(
    {
        "metal-live-reference",
        "pq2-mtp-off-token-ids",
        "pq2-mtp-on-run",
        "stock-q2_0-mtp-off-run",
        "prism-q2_0-mtp-off-run",
        "packing-token-equivalence",
    }
)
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
    prompt: PromptID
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
