"""Typed loading and validation for the pinned Bonsai 2 9B corpus."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, TypeIs

from ds4py._json import is_string_key_mapping
from typing_extensions import TypedDict

from tests.e2e.corpus import (
    CorpusCase,
    SamplingDefaults,
    finite_number,
    is_corpus_case,
    is_sampling_defaults,
    is_sha256,
)

__all__ = [
    "Bonsai29BCorpus",
    "Bonsai29BMetadata",
    "Bonsai29BTarget",
    "Bonsai29BTargets",
    "CorpusCase",
    "SamplingDefaults",
    "is_bonsai2_9b_corpus",
    "is_bonsai2_9b_metadata",
    "is_bonsai2_9b_target",
    "load_bonsai2_9b_corpus",
]

CORPUS_PATH = Path(__file__).with_name("corpus.json")

type Architecture = Literal["bonsai2_9b"]
type Backend = Literal["metal", "cuda"]
type PathEnv = Literal["BONSAI2_9B_PQ2_0", "BONSAI2_9B_PTQ1_0"]
type Quantization = Literal["PQ2_0", "PTQ1_0"]

_TARGET_KEYS = frozenset(
    {
        "architecture",
        "path_env",
        "sha256",
        "quantization",
        "sampling_defaults",
        "template_sha256",
        "repository",
        "revision",
        "filename",
        "size_bytes",
    }
)
_METADATA_KEYS = frozenset(
    {
        "architecture",
        "block_count",
        "context_length",
        "embedding_length",
        "feed_forward_length",
        "attention_head_count",
        "attention_head_count_kv",
        "attention_key_length",
        "attention_value_length",
        "rope_dimension_count",
        "rope_dimension_sections",
        "rope_freq_base",
        "layer_norm_rms_epsilon",
        "ssm_conv_kernel",
        "ssm_state_size",
        "ssm_group_count",
        "ssm_time_step_rank",
        "ssm_inner_size",
        "full_attention_interval",
        "vocab_size",
        "tensor_count",
        "hadamard_version",
        "hadamard_block_size",
        "hadamard_transform",
        "hadamard_axis",
        "hadamard_sign_mode",
        "hadamard_sign_widths",
        "hadamard_sign_count",
        "hadamard_sign_sha256",
        "hadamard_weight_names_count",
        "hadamard_inverse_weight_names",
        "hadamard_gdn_v_grouped",
        "hadamard_tied_output",
        "nextn_predict_layers",
    }
)
_CORPUS_KEYS = frozenset({"format_version", "targets", "metadata", "cases"})
_TARGETS_KEYS = frozenset({"metal", "cuda"})
_SIGN_DIGEST = "b184319e261905c9eec44b34a74aabfeaf52d0e078ff41bed83b061a34fb18fd"
_TEMPLATE_DIGEST = "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715"
_MODEL_SHA = "7a89ab48f5038c704480f60781f9b8d4035351f5f6beb7d11fad80001fde23f9"
_CUDA_MODEL_SHA = "3561df7ac7d26a71ffa991ac2db740b10841c3a350aa2676ccd3ff5d428b4e8b"
_TARGET_EXPECTATIONS: dict[Backend, dict[str, object]] = {
    "metal": {
        "path_env": "BONSAI2_9B_PQ2_0",
        "sha256": _MODEL_SHA,
        "quantization": "PQ2_0",
        "filename": "Ternary-Bonsai-2-9B-PQ2_0.gguf",
        "size_bytes": 2416851840,
    },
    "cuda": {
        "path_env": "BONSAI2_9B_PTQ1_0",
        "sha256": _CUDA_MODEL_SHA,
        "quantization": "PTQ1_0",
        "filename": "Ternary-Bonsai-2-9B-PTQ1_0.gguf",
        "size_bytes": 1997486976,
    },
}


class Bonsai29BTarget(TypedDict, closed=True):
    architecture: Architecture
    path_env: PathEnv
    sha256: str
    quantization: Quantization
    sampling_defaults: SamplingDefaults
    template_sha256: str
    repository: str
    revision: str
    filename: str
    size_bytes: int


class Bonsai29BTargets(TypedDict, closed=True):
    metal: Bonsai29BTarget
    cuda: Bonsai29BTarget


class Bonsai29BMetadata(TypedDict, closed=True):
    architecture: str
    block_count: int
    context_length: int
    embedding_length: int
    feed_forward_length: int
    attention_head_count: int
    attention_head_count_kv: int
    attention_key_length: int
    attention_value_length: int
    rope_dimension_count: int
    rope_dimension_sections: list[int]
    rope_freq_base: float
    layer_norm_rms_epsilon: float
    ssm_conv_kernel: int
    ssm_state_size: int
    ssm_group_count: int
    ssm_time_step_rank: int
    ssm_inner_size: int
    full_attention_interval: int
    vocab_size: int
    tensor_count: int
    hadamard_version: int
    hadamard_block_size: int
    hadamard_transform: str
    hadamard_axis: str
    hadamard_sign_mode: str
    hadamard_sign_widths: list[int]
    hadamard_sign_count: int
    hadamard_sign_sha256: str
    hadamard_weight_names_count: int
    hadamard_inverse_weight_names: list[str]
    hadamard_gdn_v_grouped: bool
    hadamard_tied_output: bool
    nextn_predict_layers: int


class Bonsai29BCorpus(TypedDict, closed=True):
    format_version: int
    targets: Bonsai29BTargets
    metadata: Bonsai29BMetadata
    cases: list[CorpusCase]


def _nonnegative_int(value: object) -> TypeIs[int]:
    return type(value) is int and value >= 0


def _positive_int(value: object) -> TypeIs[int]:
    return _nonnegative_int(value) and value > 0


def _string(value: object) -> TypeIs[str]:
    return isinstance(value, str) and bool(value)


def _int_list(value: object) -> TypeIs[list[int]]:
    return isinstance(value, list) and all(type(item) is int for item in value)


def _string_list(value: object) -> TypeIs[list[str]]:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _is_bonsai2_9b_target_for(value: object, backend: Backend) -> TypeIs[Bonsai29BTarget]:
    if not is_string_key_mapping(value) or set(value) != _TARGET_KEYS:
        return False
    expected = _TARGET_EXPECTATIONS[backend]
    return (
        value.get("architecture") == "bonsai2_9b"
        and value.get("path_env") == expected["path_env"]
        and value.get("sha256") == expected["sha256"]
        and is_sha256(value.get("sha256"))
        and value.get("quantization") == expected["quantization"]
        and is_sampling_defaults(value.get("sampling_defaults"))
        and value["sampling_defaults"] == {"temperature": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.0}
        and value.get("template_sha256") == _TEMPLATE_DIGEST
        and is_sha256(value.get("template_sha256"))
        and value.get("repository") == "prism-ml/Ternary-Bonsai-2-9B-gguf"
        and value.get("revision") == "82265ccc78ddaac4700286a35e9badcc32376dd9"
        and value.get("filename") == expected["filename"]
        and type(value.get("size_bytes")) is int
        and value.get("size_bytes") == expected["size_bytes"]
    )


def is_bonsai2_9b_target(value: object) -> TypeIs[Bonsai29BTarget]:
    return _is_bonsai2_9b_target_for(value, "metal") or _is_bonsai2_9b_target_for(value, "cuda")


def is_bonsai2_9b_metadata(value: object) -> TypeIs[Bonsai29BMetadata]:
    if not is_string_key_mapping(value) or set(value) != _METADATA_KEYS:
        return False
    if (
        value.get("architecture") != "qwen35"
        or not _positive_int(value.get("block_count"))
        or value.get("block_count") != 32
        or not _positive_int(value.get("embedding_length"))
        or value.get("embedding_length") != 4096
        or not _positive_int(value.get("feed_forward_length"))
        or value.get("feed_forward_length") != 12288
        or value.get("attention_head_count") != 16
        or value.get("attention_head_count_kv") != 4
        or value.get("attention_key_length") != 256
        or value.get("attention_value_length") != 256
        or value.get("rope_dimension_count") != 64
        or not _int_list(value.get("rope_dimension_sections"))
        or value.get("rope_dimension_sections") != [11, 11, 10, 0]
        or value.get("ssm_conv_kernel") != 4
        or value.get("ssm_state_size") != 128
        or value.get("ssm_group_count") != 16
        or value.get("ssm_time_step_rank") != 32
        or value.get("ssm_inner_size") != 4096
        or value.get("full_attention_interval") != 4
        or value.get("context_length") != 262144
        or value.get("vocab_size") != 248320
        or value.get("tensor_count") != 427
    ):
        return False
    if not (
        _positive_int(value.get("hadamard_version"))
        and value.get("hadamard_version") == 1
        and _positive_int(value.get("hadamard_block_size"))
        and value.get("hadamard_block_size") == 4096
        and value.get("hadamard_transform") == "normalized-sylvester-walsh-hadamard"
        and value.get("hadamard_axis") == "input-last-dimension"
        and value.get("hadamard_sign_mode") == "explicit"
        and _int_list(value.get("hadamard_sign_widths"))
        and value.get("hadamard_sign_widths") == [4096, 12288]
        and value.get("hadamard_sign_count") == 16384
        and value.get("hadamard_sign_sha256") == _SIGN_DIGEST
        and is_sha256(value.get("hadamard_sign_sha256"))
        and value.get("hadamard_weight_names_count") == 201
        and _string_list(value.get("hadamard_inverse_weight_names"))
        and value.get("hadamard_inverse_weight_names") == ["token_embd.weight"]
        and value.get("hadamard_gdn_v_grouped") is True
        and value.get("hadamard_tied_output") is False
        and type(value.get("nextn_predict_layers")) is int
        and value.get("nextn_predict_layers") == 0
    ):
        return False
    if not (
        finite_number(value.get("rope_freq_base"))
        and value.get("rope_freq_base") == 10000000.0
        and finite_number(value.get("layer_norm_rms_epsilon"))
        and value.get("layer_norm_rms_epsilon") == 9.999999974752427e-07
    ):
        return False
    return all(
        _positive_int(value.get(field))
        for field in (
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
            "context_length",
            "vocab_size",
            "tensor_count",
            "hadamard_sign_count",
            "hadamard_weight_names_count",
        )
    )


def is_bonsai2_9b_corpus(value: object) -> TypeIs[Bonsai29BCorpus]:
    if not is_string_key_mapping(value) or set(value) != _CORPUS_KEYS:
        return False
    if type(value.get("format_version")) is not int or value.get("format_version") != 1:
        return False
    targets = value.get("targets")
    if (
        not is_string_key_mapping(targets)
        or set(targets) != _TARGETS_KEYS
        or not _is_bonsai2_9b_target_for(targets.get("metal"), "metal")
        or not _is_bonsai2_9b_target_for(targets.get("cuda"), "cuda")
    ):
        return False
    if not is_bonsai2_9b_metadata(value.get("metadata")):
        return False
    cases = value.get("cases")
    if not isinstance(cases, list) or not cases:
        return False
    return all(is_corpus_case(case) for case in cases)


def load_bonsai2_9b_corpus() -> Bonsai29BCorpus:
    data: object = json.loads(CORPUS_PATH.read_text())
    if not is_bonsai2_9b_corpus(data):
        raise ValueError(f"invalid Bonsai 2 9B corpus: {CORPUS_PATH}")
    return data
