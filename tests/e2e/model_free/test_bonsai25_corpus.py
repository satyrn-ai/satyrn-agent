"""Malformed-input coverage for the pinned Bonsai 2.5 reference contract."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import cast

import pytest
from ds4py._json import is_string_key_mapping

from tests.e2e.bonsai25 import corpus as bonsai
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


def _model(path_env: str, sha256: str, quantization: str, filename: str) -> dict[str, object]:
    return {
        "repository": "prism-ml/Ternary-Bonsai-2.5-27B-GGUF",
        "revision": "a" * 40,
        "filename": filename,
        "size_bytes": 1,
        "target": _target(path_env, sha256, quantization),
    }


def _metadata() -> list[dict[str, object]]:
    return [
        {"key": "prism.hadamard.version", "value_type": "int", "value": 1},
        {"key": "prism.hadamard.block_size", "value_type": "int", "value": 1024},
        {
            "key": "prism.hadamard.transform",
            "value_type": "string",
            "value": "normalized-sylvester-walsh-hadamard",
        },
    ]


def _tensor(name: str, *, mtp_only: bool = False, higher_precision: bool = False) -> dict[str, object]:
    return {
        "name": name,
        "shape": [5120, 5120],
        "dtype": "PTQ1_0",
        "transform": None,
        "mtp_only": mtp_only,
        "higher_precision": higher_precision,
    }


def _inventory() -> dict[str, object]:
    return {
        "architecture": "qwen35",
        "context": {
            "block_count": 65,
            "nextn_predict_layers": 1,
            "context_length": 262144,
            "embedding_length": 5120,
            "feed_forward_length": 17408,
            "attention_head_count": 24,
            "attention_head_count_kv": 4,
            "attention_key_length": 256,
            "attention_value_length": 256,
            "rope_dimension_sections": [11, 11, 10, 0],
            "rope_freq_base": 10000000.0,
            "rope_dimension_count": 64,
            "ssm_conv_kernel": 4,
            "ssm_state_size": 128,
            "ssm_group_count": 16,
            "ssm_time_step_rank": 48,
            "ssm_inner_size": 6144,
            "full_attention_interval": 4,
            "layer_norm_rms_epsilon": 1e-06,
        },
        "chat_template_sha256": "b" * 64,
        "hadamard": {
            "version": 1,
            "block_size": 1024,
            "transform": "normalized-sylvester-walsh-hadamard",
            "axis": "input-last-dimension",
            "sign_mode": "explicit",
            "sign_widths": [4],
            "sign_values": [1, -1, 1, 1],
            "weight_names": ["output.weight"],
            "inverse_weight_names": ["token_embd.weight"],
            "gdn_v_grouped": True,
            "tied_output": False,
        },
        "tensors": [_tensor("output.weight"), _tensor("blk.64.ffn_up.weight", mtp_only=True)],
        "mtp_only_tensors": ["blk.64.ffn_up.weight"],
        "higher_precision_tensors": [],
        "tied_output": False,
        "draft_vocabulary": {"shared_with_target": True, "size": 248320, "mapping": None},
        "fingerprint": {
            "architecture": "qwen35",
            "variant": "bonsai25",
            "required_metadata": _metadata(),
            "required_tensors": ["output.weight"],
            "mtp_independent": True,
        },
    }


def _run(*, mtp: str = "off", oracle: bool = True) -> dict[str, object]:
    offered = 1 if mtp == "on" else 0
    accepted = 1 if mtp == "on" else 0
    return {
        "runtime": "prism",
        "model": "cuda",
        "packing": "PTQ1_0",
        "mtp": mtp,
        "oracle": oracle,
        "seed": 1,
        "temperature": 0.0,
        "max_tokens": 8,
        "token_ids": [1, 2, 3],
        "selected_logits": [0.5, -0.25],
        "prefill_tokens_per_second": 10.0,
        "decode_tokens_per_second": 5.0,
        "mtp_drafts_offered": offered,
        "mtp_drafts_accepted": accepted,
        "command": "llama-cli -m model.gguf -p prompt",
    }


def _prompt(prompt_id: str) -> dict[str, object]:
    return {
        "id": prompt_id,
        "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
        "tools": [],
        "rendered": "<|im_start|>user\nReply with exactly: OK<|im_end|>",
        "token_ids": [1, 2, 3],
        "runs": [_run(mtp="on"), _run()],
    }


def _document() -> dict[str, object]:
    return {
        "format_version": 1,
        "runtime_pins": {
            "stock": {
                "repository": "ggml-org/llama.cpp",
                "release": "b11556",
                "commit": "c" * 40,
            },
            "prism": {
                "repository": "PrismML-Eng/llama.cpp",
                "release": "prism-b12220-41c86f7",
                "commit": "d" * 40,
            },
        },
        "models": {
            "q2_0": _model(
                "BONSAI25_Q2_0",
                "1" * 64,
                "Q2_0",
                "Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf",
            ),
            "metal": _model(
                "BONSAI25_PQ2_0_MTP",
                "2" * 64,
                "PQ2_0",
                "Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf",
            ),
            "cuda": _model(
                "BONSAI25_PTQ1_0_MTP",
                "3" * 64,
                "PTQ1_0",
                "Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf",
            ),
        },
        "tensor_inventory": {
            "q2_0": _inventory(),
            "metal": _inventory(),
            "cuda": _inventory(),
        },
        "prompts": [_prompt(prompt_id) for prompt_id in _PROMPTS],
        "packing_comparison": {
            "baseline": "Q2_0",
            "comparisons": [
                {
                    "packing": "PQ2_0",
                    "prompt": "ordinary",
                    "position": 3,
                    "max_abs_logit_delta": 0.01,
                    "mean_abs_logit_delta": 0.001,
                    "token_mismatches": 0,
                    "expected_variation": "PQ2_0 group-128 transform grouping",
                },
                {
                    "packing": "PTQ1_0",
                    "prompt": "ordinary",
                    "position": 3,
                    "max_abs_logit_delta": 0.02,
                    "mean_abs_logit_delta": 0.002,
                    "token_mismatches": 0,
                    "expected_variation": "PTQ1_0 dense trit decoding",
                },
            ],
            "equivalent": True,
            "conclusion": "All packings decode equivalent weights within tolerance.",
        },
        "numerical_tolerances": {
            "stock_vs_prism_q2_0": {
                "max_abs_logit_delta": 0.05,
                "max_rel_logit_delta": 0.1,
                "max_token_mismatches": 0,
                "rationale": "Cross-runtime CUDA accumulation order differs.",
            },
            "q2_0_vs_default_packing": {
                "max_abs_logit_delta": 0.1,
                "max_rel_logit_delta": 0.2,
                "max_token_mismatches": 0,
                "rationale": "Transform grouping and dense trit decoding differ.",
            },
            "conclusion": "Packing equivalence holds within the recorded tolerances.",
        },
        "build_identity": {
            "stock_cuda": {
                "runtime": "stock",
                "backend": "cuda",
                "commit": "c" * 40,
                "cmake_flags": ["-DGGML_CUDA=ON"],
                "compiler": "nvcc",
                "cccl_version": "v2.8.0",
                "executed": True,
            },
            "prism_cuda": {
                "runtime": "prism",
                "backend": "cuda",
                "commit": "d" * 40,
                "cmake_flags": ["-DGGML_CUDA=ON", "-DGGML_CUDA_CCCL_VERSION=v3.4.3"],
                "compiler": "nvcc",
                "cccl_version": "v3.4.3",
                "flags": {
                    "GGML_CUDA": True,
                    "GGML_CUDA_CCCL_VERSION": "v3.4.3",
                    "GGML_CUDA_PTQ1_J128": True,
                    "GGML_CUDA_GDN_L8P": True,
                    "GGML_CUDA_FWHT_MMQ": True,
                    "GGML_CUDA_FWHT_MMQ_GLU": True,
                    "GGML_CUDA_ARN_PRE": True,
                    "LLAMA_MTP_PREFILL_LEAN": True,
                },
                "executed": True,
            },
            "prism_metal": {
                "runtime": "prism",
                "backend": "metal",
                "commit": "d" * 40,
                "cmake_flags": ["-DGGML_METAL=ON"],
                "compiler": "not executed",
                "flags": {
                    "GGML_METAL_PQ2_COEF": True,
                    "LLAMA_MTP_PREFILL_LEAN": True,
                    "GGML_METAL_SSM_CONV_ROWS": 4,
                },
                "executed": False,
            },
        },
        "backend_environment": {
            "cuda": {
                "backend": "cuda",
                "hardware": "NVIDIA GeForce RTX 3060",
                "os": "Linux",
                "driver": "595.71.05",
                "toolkit": "CUDA 12.9",
                "executed": True,
                "notes": "sm_86 consumer/Ampere gate.",
            },
            "metal": {
                "backend": "metal",
                "hardware": "not available",
                "os": "not measured",
                "driver": "not measured",
                "toolkit": "not measured",
                "executed": False,
                "notes": "No Apple Silicon host was available.",
            },
        },
        "reference_acceptance": {
            "model_hashes_match": True,
            "required_prompts": list(_PROMPTS),
            "commands": ["sha256sum model.gguf"],
            "blocked_gates": ["metal-behavior"],
        },
    }


def _mapping(parent: Mapping[str, object], key: str) -> dict[str, object]:
    value = parent[key]
    assert is_string_key_mapping(value)
    return dict(value)


def test_valid_reference_is_accepted() -> None:
    assert bonsai.is_reference(_document())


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
    raw_prompt = prompts[0]
    assert is_string_key_mapping(raw_prompt)
    prompt = dict(raw_prompt)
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
    stock["max_abs_logit_delta"] = value
    tolerances["stock_vs_prism_q2_0"] = stock
    document["numerical_tolerances"] = tolerances

    assert not bonsai.is_reference(document)


def test_reference_rejects_missing_build_identity() -> None:
    document = _document()
    builds = _mapping(document, "build_identity")
    del builds["prism_cuda"]
    document["build_identity"] = builds

    assert not bonsai.is_reference(document)


@pytest.mark.parametrize(("field", "value"), [("mtp_drafts_accepted", 0), ("mtp_drafts_offered", 0)])
def test_reference_rejects_zero_oracle_mtp_acceptance(field: str, value: int) -> None:
    document = _document()
    prompts = cast("list[object]", document["prompts"])
    raw_prompt = prompts[0]
    assert is_string_key_mapping(raw_prompt)
    prompt = dict(raw_prompt)
    runs = cast("list[object]", prompt["runs"])
    raw_run = runs[0]
    assert is_string_key_mapping(raw_run)
    run = dict(raw_run)
    run[field] = value
    runs[0] = run
    prompt["runs"] = runs
    prompts[0] = prompt

    assert not bonsai.is_reference(document)


def test_reference_rejects_accepted_drafts_above_offered() -> None:
    document = _document()
    prompts = cast("list[object]", document["prompts"])
    raw_prompt = prompts[0]
    assert is_string_key_mapping(raw_prompt)
    prompt = dict(raw_prompt)
    runs = cast("list[object]", prompt["runs"])
    raw_run = runs[0]
    assert is_string_key_mapping(raw_run)
    run = dict(raw_run)
    run["mtp_drafts_accepted"] = 2
    runs[0] = run
    prompt["runs"] = runs
    prompts[0] = prompt

    assert not bonsai.is_reference(document)


def test_reference_requires_every_reference_prompt() -> None:
    document = _document()
    prompts = cast("list[object]", document["prompts"])
    del prompts[-1]

    assert not bonsai.is_reference(document)


def test_reference_rejects_non_finite_selected_logits() -> None:
    document = _document()
    prompts = cast("list[object]", document["prompts"])
    raw_prompt = prompts[0]
    assert is_string_key_mapping(raw_prompt)
    prompt = dict(raw_prompt)
    runs = cast("list[object]", prompt["runs"])
    raw_run = runs[0]
    assert is_string_key_mapping(raw_run)
    run = dict(raw_run)
    run["selected_logits"] = [float("nan")]
    runs[0] = run
    prompt["runs"] = runs
    prompts[0] = prompt

    assert not bonsai.is_reference(document)


def test_reference_rejects_unverified_model_hashes() -> None:
    document = _document()
    acceptance = _mapping(document, "reference_acceptance")
    acceptance["model_hashes_match"] = False
    document["reference_acceptance"] = acceptance

    assert not bonsai.is_reference(document)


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
