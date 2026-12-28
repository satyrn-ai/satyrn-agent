from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest
from ds4py import agent_cli

from satyrn_agent.capabilities.minimum_remediations import RuntimeInputs
from satyrn_agent.cli import SatyrnAgentExtension
from tests.e2e.model_free._harness import native_for, open_harness


def _resolve_inputs(tmp_path: Path, argv: list[str]) -> RuntimeInputs:
    extension = SatyrnAgentExtension()
    args = agent_cli.parser(extension).parse_args(argv)
    extension.resolve_extension_config(args, tmp_path)
    assert isinstance(extension._runtime_inputs, RuntimeInputs)
    return extension._runtime_inputs


def _event_logs(root: Path) -> list[dict[str, object]]:
    return [
        cast("dict[str, object]", json.loads(line))
        for path in sorted(root.glob("home/sessions/*/events.jsonl"))
        for line in path.read_text(encoding="utf-8").splitlines()
    ]


def _configuration(root: Path) -> dict[str, object]:
    return next(
        cast("dict[str, object]", record["payload"])
        for record in _event_logs(root)
        if record["kind"] == "configuration_effective"
    )


def test_record_model_profile_defaults_to_off(tmp_path: Path) -> None:
    assert _resolve_inputs(tmp_path, []).record_model_profile is False
    assert _resolve_inputs(tmp_path, ["--record-model-profile"]).record_model_profile is True


def test_default_configuration_event_omits_model_profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with open_harness(
        tmp_path,
        native_for("answer"),
        ["--dflash", "off", "--nothink", "--no-context-files", "--no-skills"],
        monkeypatch,
    ):
        pass
    assert "model_profile" not in _configuration(tmp_path)


def test_record_model_profile_reports_effective_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native = native_for("answer")
    native.config["model_family"] = "bonsai2_9b"
    with open_harness(
        tmp_path,
        native,
        [
            "--dflash",
            "off",
            "--nothink",
            "--no-context-files",
            "--no-skills",
            "--ctx",
            "20480",
            "--tokens",
            "4096",
            "--seed",
            "1",
            "--temp",
            "0.7",
            "--top-p",
            "0.8",
            "--top-k",
            "20",
            "--record-model-profile",
        ],
        monkeypatch,
    ):
        pass
    configuration = _configuration(tmp_path)
    assert configuration["model_profile"] == {
        "context_window": 20480,
        "max_output_tokens": 4096,
        "seed": 1,
        "temperature": pytest.approx(0.7),
        "top_p": pytest.approx(0.8),
        "top_k": 20,
        "min_p": pytest.approx(0.0),
        "presence_penalty": pytest.approx(1.5),
        "thinking": "off",
    }
