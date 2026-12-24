"""Contract and malformed-input coverage for the pinned Bonsai 2 9B corpus."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import cast

import pytest
from ds4py._json import is_string_key_mapping

from tests.e2e.bonsai2_9b import corpus as bonsai
from tests.e2e.bonsai2_9b import reference as bonsai_reference
from tests.e2e.bonsai2_9b.corpus import Backend


def _document() -> dict[str, object]:
    return cast("dict[str, object]", copy.deepcopy(bonsai.load_bonsai2_9b_corpus()))


def _target(document: Mapping[str, object], backend: Backend = "metal") -> dict[str, object]:
    targets = document["targets"]
    assert is_string_key_mapping(targets)
    value = targets[backend]
    assert is_string_key_mapping(value)
    return cast("dict[str, object]", value)


def _metadata(document: Mapping[str, object]) -> dict[str, object]:
    value = document["metadata"]
    assert is_string_key_mapping(value)
    return cast("dict[str, object]", value)


def _set(document: dict[str, object], key: str, value: object) -> None:
    document[key] = value


def _set_sampling(document: dict[str, object], key: str, value: object) -> None:
    sampling = cast("dict[str, object]", document["sampling_defaults"])
    sampling[key] = value


def _remove(document: dict[str, object], key: str) -> None:
    document.pop(key)


def test_checked_in_corpus_is_valid() -> None:
    document = bonsai.load_bonsai2_9b_corpus()

    assert bonsai.is_bonsai2_9b_corpus(document)
    assert document["format_version"] == 1
    target = _target(cast("Mapping[str, object]", document))
    sampling = {"temperature": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.0}
    assert target == {
        "architecture": "bonsai2_9b",
        "path_env": "BONSAI2_9B_PQ2_0",
        "sha256": "7a89ab48f5038c704480f60781f9b8d4035351f5f6beb7d11fad80001fde23f9",
        "quantization": "PQ2_0",
        "sampling_defaults": sampling,
        "template_sha256": "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715",
        "repository": "prism-ml/Ternary-Bonsai-2-9B-gguf",
        "revision": "82265ccc78ddaac4700286a35e9badcc32376dd9",
        "filename": "Ternary-Bonsai-2-9B-PQ2_0.gguf",
        "size_bytes": 2416851840,
    }
    assert _target(cast("Mapping[str, object]", document), "cuda") == {
        "architecture": "bonsai2_9b",
        "path_env": "BONSAI2_9B_PTQ1_0",
        "sha256": "3561df7ac7d26a71ffa991ac2db740b10841c3a350aa2676ccd3ff5d428b4e8b",
        "quantization": "PTQ1_0",
        "sampling_defaults": sampling,
        "template_sha256": "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715",
        "repository": "prism-ml/Ternary-Bonsai-2-9B-gguf",
        "revision": "82265ccc78ddaac4700286a35e9badcc32376dd9",
        "filename": "Ternary-Bonsai-2-9B-PTQ1_0.gguf",
        "size_bytes": 1997486976,
    }
    assert [case["name"] for case in document["cases"]] == [
        "ordinary",
        "thinking",
        "non-thinking",
        "native-tool",
        "multi-turn",
    ]


def test_target_rejects_mutations() -> None:
    mutations: dict[str, Callable[[dict[str, object]], None]] = {
        "architecture": lambda t: _set(t, "architecture", "bonsai25"),
        "path_env": lambda t: _set(t, "path_env", "BONSAI25_PQ2_0_MTP"),
        "sha256": lambda t: _set(t, "sha256", "0" * 64),
        "quantization": lambda t: _set(t, "quantization", "Q2_0"),
        "template_sha256": lambda t: _set(t, "template_sha256", "1" * 64),
        "repository": lambda t: _set(t, "repository", "prism-ml/Ternary-Bonsai-2.5-27B-GGUF"),
        "revision": lambda t: _set(t, "revision", "0" * 40),
        "filename": lambda t: _set(t, "filename", "Ternary-Bonsai-2-9B-Q2_0.gguf"),
        "size_bytes": lambda t: _set(t, "size_bytes", 1),
        "temperature": lambda t: _set_sampling(t, "temperature", 0.7),
        "top_k": lambda t: _set_sampling(t, "top_k", 0),
        "top_p": lambda t: _set_sampling(t, "top_p", 0.8),
        "min_p": lambda t: _set_sampling(t, "min_p", 0.05),
        "unknown": lambda t: _set(t, "extra", True),
        "missing": lambda t: _remove(t, "filename"),
        "wrong_type": lambda t: _set(t, "size_bytes", "2416851840"),
    }
    for name, mutate in mutations.items():
        document = _document()
        mutate(_target(document))
        assert not bonsai.is_bonsai2_9b_corpus(document), name
    cuda_mutations: dict[str, Callable[[dict[str, object]], None]] = {
        "path_env": lambda t: _set(t, "path_env", "BONSAI2_9B_PQ2_0"),
        "sha256": lambda t: _set(t, "sha256", "7a89ab48f5038c704480f60781f9b8d4035351f5f6beb7d11fad80001fde23f9"),
        "quantization": lambda t: _set(t, "quantization", "PQ2_0"),
        "filename": lambda t: _set(t, "filename", "Ternary-Bonsai-2-9B-PQ2_0.gguf"),
        "size_bytes": lambda t: _set(t, "size_bytes", 2416851840),
    }
    for name, mutate in cuda_mutations.items():
        document = _document()
        mutate(_target(document, "cuda"))
        assert not bonsai.is_bonsai2_9b_corpus(document), f"cuda {name}"


def test_metadata_rejects_mutations() -> None:
    mutations: dict[str, Callable[[dict[str, object]], None]] = {
        "architecture": lambda m: _set(m, "architecture", "qwen4exp"),
        "block_count": lambda m: _set(m, "block_count", 64),
        "embedding_length": lambda m: _set(m, "embedding_length", 5120),
        "feed_forward_length": lambda m: _set(m, "feed_forward_length", 17408),
        "attention_head_count": lambda m: _set(m, "attention_head_count", 24),
        "ssm_time_step_rank": lambda m: _set(m, "ssm_time_step_rank", 48),
        "ssm_inner_size": lambda m: _set(m, "ssm_inner_size", 6144),
        "context_length": lambda m: _set(m, "context_length", 131072),
        "vocab_size": lambda m: _set(m, "vocab_size", 151936),
        "tensor_count": lambda m: _set(m, "tensor_count", 428),
        "hadamard_version": lambda m: _set(m, "hadamard_version", 2),
        "hadamard_block_size": lambda m: _set(m, "hadamard_block_size", 1024),
        "hadamard_sign_widths": lambda m: _set(m, "hadamard_sign_widths", [5120, 6144, 17408]),
        "hadamard_sign_count": lambda m: _set(m, "hadamard_sign_count", 28672),
        "hadamard_sign_sha256": lambda m: _set(m, "hadamard_sign_sha256", "9" * 64),
        "hadamard_weight_names_count": lambda m: _set(m, "hadamard_weight_names_count", 401),
        "hadamard_inverse_weight_names": lambda m: _set(m, "hadamard_inverse_weight_names", []),
        "hadamard_gdn_v_grouped": lambda m: _set(m, "hadamard_gdn_v_grouped", False),
        "hadamard_tied_output": lambda m: _set(m, "hadamard_tied_output", True),
        "nextn_predict_layers": lambda m: _set(m, "nextn_predict_layers", 1),
        "unknown": lambda m: _set(m, "extra", True),
        "missing": lambda m: _remove(m, "tensor_count"),
        "wrong_type": lambda m: _set(m, "block_count", "32"),
    }
    for name, mutate in mutations.items():
        document = _document()
        mutate(_metadata(document))
        assert not bonsai.is_bonsai2_9b_corpus(document), name


def test_corpus_rejects_unknown_fields_and_wrong_types() -> None:
    document = _document()
    document["extra"] = True
    assert not bonsai.is_bonsai2_9b_corpus(document)

    for top_value in (None, [], "corpus", 1):
        assert not bonsai.is_bonsai2_9b_corpus(top_value)

    for format_version in (0, 2, "1", True):
        document = _document()
        document["format_version"] = format_version
        assert not bonsai.is_bonsai2_9b_corpus(document)

    document = _document()
    document["cases"] = []
    assert not bonsai.is_bonsai2_9b_corpus(document)

    document = _document()
    cases = cast("list[dict[str, object]]", document["cases"])
    cases[0]["branches"] = ["not-a-branch"]
    assert not bonsai.is_bonsai2_9b_corpus(document)


def test_corpus_rejects_invalid_target_collections() -> None:
    def missing_cuda(document: dict[str, object]) -> None:
        targets = cast("dict[str, object]", document["targets"])
        targets.pop("cuda")

    def extra_backend(document: dict[str, object]) -> None:
        targets = cast("dict[str, object]", document["targets"])
        targets["rocm"] = targets["cuda"]

    def targets_is_a_list(document: dict[str, object]) -> None:
        document["targets"] = []

    mutations: dict[str, Callable[[dict[str, object]], None]] = {
        "missing-cuda": missing_cuda,
        "extra-backend": extra_backend,
        "targets-is-a-list": targets_is_a_list,
    }
    for name, mutate in mutations.items():
        document = _document()
        mutate(document)
        assert not bonsai.is_bonsai2_9b_corpus(document), name


def test_27b_target_is_not_9b() -> None:
    assert not bonsai.is_bonsai2_9b_target(
        {
            "architecture": "bonsai25",
            "path_env": "BONSAI25_PQ2_0_MTP",
            "sha256": "ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23",
            "quantization": "PQ2_0",
            "sampling_defaults": {"temperature": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.0},
        }
    )


def test_load_rejects_invalid_checked_in_document(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    invalid = tmp_path / "corpus.json"
    invalid.write_text(json.dumps({"format_version": 1}))
    monkeypatch.setattr(bonsai, "CORPUS_PATH", invalid)

    with pytest.raises(ValueError, match="invalid Bonsai 2 9B corpus"):
        bonsai.load_bonsai2_9b_corpus()


def _reference_document() -> dict[str, object]:
    return cast("dict[str, object]", copy.deepcopy(bonsai_reference.load_bonsai2_9b_reference()))


def test_checked_in_reference_is_valid_and_captured() -> None:
    document = bonsai_reference.load_bonsai2_9b_reference()

    assert bonsai_reference.is_bonsai2_9b_reference(document)
    assert document["model"]["sha256"] == "7a89ab48f5038c704480f60781f9b8d4035351f5f6beb7d11fad80001fde23f9"
    assert document["captured"] is True
    assert [capture["prompt"] for capture in document["captures"]] == [
        "ordinary",
        "thinking",
        "non-thinking",
        "native-tool",
        "multi-turn",
    ]
    assert document["tolerances"]["max_abs_logprob_delta"] == 0.12
    assert document["tolerances"]["max_token_mismatches"] == 0


def test_reference_rejects_identity_and_tolerance_mutations() -> None:
    def _mutate_model(key: str, value: object) -> None:
        document = _reference_document()
        model = cast("dict[str, object]", document["model"])
        model[key] = value
        assert not bonsai_reference.is_bonsai2_9b_reference(document)

    _mutate_model("sha256", "0" * 64)
    _mutate_model("template_sha256", "1" * 64)
    _mutate_model("revision", "0" * 40)
    _mutate_model("filename", "Ternary-Bonsai-2-9B-PTQ1_0.gguf")
    _mutate_model("architecture", "bonsai25")
    _mutate_model("quantization", "Q2_0")
    _mutate_model("size_bytes", 1)
    _mutate_model("extra", True)

    document = _reference_document()
    tolerances = cast("dict[str, object]", document["tolerances"])
    tolerances["max_abs_logprob_delta"] = float("nan")
    assert not bonsai_reference.is_bonsai2_9b_reference(document)

    document = _reference_document()
    tolerances = cast("dict[str, object]", document["tolerances"])
    tolerances["max_abs_logprob_delta"] = -0.1
    assert not bonsai_reference.is_bonsai2_9b_reference(document)

    document = _reference_document()
    runtime = cast("dict[str, object]", document["runtime"])
    runtime["release"] = "prism-other"
    assert not bonsai_reference.is_bonsai2_9b_reference(document)


def test_reference_rejects_bad_capture_states_and_prompts() -> None:
    document = _reference_document()
    document["captured"] = False
    assert not bonsai_reference.is_bonsai2_9b_reference(document)

    document = _reference_document()
    document["captures"] = []
    assert not bonsai_reference.is_bonsai2_9b_reference(document)

    document = _reference_document()
    document["captures"] = [{}]
    assert not bonsai_reference.is_bonsai2_9b_reference(document)

    document = _reference_document()
    tolerances = cast("dict[str, object]", document["tolerances"])
    tolerances["max_token_mismatches"] = None
    assert not bonsai_reference.is_bonsai2_9b_reference(document)

    document = _reference_document()
    prompts = cast("list[object]", document["prompts"])
    prompts.pop()
    assert not bonsai_reference.is_bonsai2_9b_reference(document)

    document = _reference_document()
    prompts = cast("list[dict[str, object]]", document["prompts"])
    prompts[0]["think"] = "high"
    assert not bonsai_reference.is_bonsai2_9b_reference(document)

    document = _reference_document()
    document["extra"] = True
    assert not bonsai_reference.is_bonsai2_9b_reference(document)


def test_load_rejects_invalid_reference(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    invalid = tmp_path / "reference.json"
    invalid.write_text(json.dumps({"format_version": 1}))
    monkeypatch.setattr(bonsai_reference, "REFERENCE_PATH", invalid)

    with pytest.raises(ValueError, match="invalid Bonsai 2 9B reference"):
        bonsai_reference.load_bonsai2_9b_reference()
