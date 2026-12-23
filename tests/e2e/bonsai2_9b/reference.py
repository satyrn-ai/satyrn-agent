"""Typed loading and validation for the Bonsai 2 9B reference contract."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, TypeIs, cast

from ds4py._json import is_string_key_mapping
from typing_extensions import TypedDict

from tests.e2e.corpus import (
    SamplingDefaults,
    finite_number,
    is_sampling_defaults,
    is_sha256,
    nonnegative_int,
)

__all__ = [
    "Bonsai29BReference",
    "ReferenceCapture",
    "ReferenceModel",
    "ReferencePrompt",
    "ReferenceRuntime",
    "ReferenceTolerances",
    "is_bonsai2_9b_reference",
    "load_bonsai2_9b_reference",
]

REFERENCE_PATH = Path(__file__).with_name("reference.json")

type PromptID = Literal["ordinary", "thinking", "non-thinking", "native-tool", "multi-turn"]
_PROMPT_IDS = frozenset[PromptID](("ordinary", "thinking", "non-thinking", "native-tool", "multi-turn"))
_MODEL_KEYS = frozenset(
    {
        "architecture",
        "quantization",
        "repository",
        "revision",
        "filename",
        "size_bytes",
        "sha256",
        "template_sha256",
        "sampling_defaults",
    }
)
_RUNTIME_KEYS = frozenset({"repository", "release", "commit"})
_TOLERANCE_KEYS = frozenset({"max_abs_logprob_delta", "max_token_mismatches", "rationale"})
_PROMPT_KEYS = frozenset({"id", "prompt", "think", "max_tokens", "prompt_token_ids"})
_CAPTURE_KEYS = frozenset({"prompt", "token_ids", "selected_logprobs", "model_sha256", "runtime"})
_REFERENCE_KEYS = frozenset({"format_version", "model", "runtime", "tolerances", "prompts", "captures", "captured"})
_MODEL_SHA = "7a89ab48f5038c704480f60781f9b8d4035351f5f6beb7d11fad80001fde23f9"
_TEMPLATE_SHA = "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715"


class ReferenceModel(TypedDict, closed=True):
    architecture: Literal["bonsai2_9b"]
    quantization: Literal["PQ2_0"]
    repository: str
    revision: str
    filename: str
    size_bytes: int
    sha256: str
    template_sha256: str
    sampling_defaults: SamplingDefaults


class ReferenceRuntime(TypedDict, closed=True):
    repository: str
    release: str
    commit: str | None


class ReferenceTolerances(TypedDict, closed=True):
    max_abs_logprob_delta: float | None
    max_token_mismatches: int | None
    rationale: str


class ReferencePrompt(TypedDict, closed=True):
    id: PromptID
    prompt: str
    think: int
    max_tokens: int
    prompt_token_ids: list[int]


class ReferenceCapture(TypedDict, closed=True):
    prompt: PromptID
    token_ids: list[int]
    selected_logprobs: list[float]
    model_sha256: str
    runtime: str


class Bonsai29BReference(TypedDict, closed=True):
    format_version: int
    model: ReferenceModel
    runtime: ReferenceRuntime
    tolerances: ReferenceTolerances
    prompts: list[ReferencePrompt]
    captures: list[ReferenceCapture]
    captured: bool


def _string(value: object) -> TypeIs[str]:
    return isinstance(value, str) and bool(value)


def _int_list(value: object) -> TypeIs[list[int]]:
    return isinstance(value, list) and all(type(item) is int for item in value)


def _float_list(value: object) -> TypeIs[list[float]]:
    return isinstance(value, list) and all(finite_number(item) for item in value)


def _is_model(value: object) -> TypeIs[ReferenceModel]:
    if not is_string_key_mapping(value) or set(value) != _MODEL_KEYS:
        return False
    return (
        value.get("architecture") == "bonsai2_9b"
        and value.get("quantization") == "PQ2_0"
        and value.get("repository") == "prism-ml/Ternary-Bonsai-2-9B-gguf"
        and value.get("revision") == "82265ccc78ddaac4700286a35e9badcc32376dd9"
        and value.get("filename") == "Ternary-Bonsai-2-9B-PQ2_0.gguf"
        and type(value.get("size_bytes")) is int
        and value.get("size_bytes") == 2416851840
        and value.get("sha256") == _MODEL_SHA
        and is_sha256(value.get("sha256"))
        and value.get("template_sha256") == _TEMPLATE_SHA
        and is_sha256(value.get("template_sha256"))
        and is_sampling_defaults(value.get("sampling_defaults"))
        and value["sampling_defaults"] == {"temperature": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.0}
    )


def _is_runtime(value: object) -> TypeIs[ReferenceRuntime]:
    if not is_string_key_mapping(value) or set(value) != _RUNTIME_KEYS:
        return False
    commit = value.get("commit")
    return (
        value.get("repository") == "PrismML-Eng/llama.cpp"
        and value.get("release") == "prism-b12389-d9963a7"
        and (commit is None or (isinstance(commit, str) and len(commit) in {40, 64}))
    )


def _is_tolerances(value: object) -> TypeIs[ReferenceTolerances]:
    if not is_string_key_mapping(value) or set(value) != _TOLERANCE_KEYS:
        return False
    delta = value.get("max_abs_logprob_delta")
    mismatches = value.get("max_token_mismatches")
    if delta is not None and (not finite_number(delta) or delta < 0):
        return False
    if mismatches is not None and (type(mismatches) is not int or mismatches < 0):
        return False
    return _string(value.get("rationale"))


def _is_prompt(value: object) -> TypeIs[ReferencePrompt]:
    if not is_string_key_mapping(value) or set(value) != _PROMPT_KEYS:
        return False
    if value.get("id") not in _PROMPT_IDS:
        return False
    if not _string(value.get("prompt")):
        return False
    if type(value.get("think")) is not int or value.get("think") not in {0, 1, 2, 3, 4}:
        return False
    max_tokens = value.get("max_tokens")
    if not nonnegative_int(max_tokens) or max_tokens <= 0:
        return False
    prompt_token_ids = value.get("prompt_token_ids")
    return _int_list(prompt_token_ids) and len(prompt_token_ids) > 0


def _is_capture(value: object) -> TypeIs[ReferenceCapture]:
    if not is_string_key_mapping(value) or set(value) != _CAPTURE_KEYS:
        return False
    if value.get("prompt") not in _PROMPT_IDS:
        return False
    token_ids = value.get("token_ids")
    logprobs = value.get("selected_logprobs")
    if not _int_list(token_ids) or not _float_list(logprobs):
        return False
    if len(token_ids) != len(logprobs):
        return False
    return value.get("model_sha256") == _MODEL_SHA and _string(value.get("runtime"))


def is_bonsai2_9b_reference(value: object) -> TypeIs[Bonsai29BReference]:
    if not is_string_key_mapping(value) or set(value) != _REFERENCE_KEYS:
        return False
    prompts = value.get("prompts")
    captures = value.get("captures")
    captured = value.get("captured")
    tolerance = value.get("tolerances")
    if (
        type(value.get("format_version")) is not int
        or value.get("format_version") != 1
        or not _is_model(value.get("model"))
        or not _is_runtime(value.get("runtime"))
        or not _is_tolerances(tolerance)
        or not isinstance(prompts, list)
        or not prompts
        or not all(_is_prompt(prompt) for prompt in prompts)
        or not isinstance(captures, list)
        or not all(_is_capture(capture) for capture in captures)
        or not isinstance(captured, bool)
    ):
        return False
    typed_prompts = cast("list[ReferencePrompt]", prompts)
    typed_captures = cast("list[ReferenceCapture]", captures)
    typed_tolerances = tolerance
    if [prompt["id"] for prompt in typed_prompts] != [
        "ordinary",
        "thinking",
        "non-thinking",
        "native-tool",
        "multi-turn",
    ]:
        return False
    if captured and (
        typed_tolerances["max_abs_logprob_delta"] is None
        or typed_tolerances["max_token_mismatches"] is None
        or {capture["prompt"] for capture in typed_captures} != set(_PROMPT_IDS)
    ):
        return False
    return bool(captured or not typed_captures)


def load_bonsai2_9b_reference() -> Bonsai29BReference:
    data: object = json.loads(REFERENCE_PATH.read_text())
    if not is_bonsai2_9b_reference(data):
        raise ValueError(f"invalid Bonsai 2 9B reference: {REFERENCE_PATH}")
    return data
