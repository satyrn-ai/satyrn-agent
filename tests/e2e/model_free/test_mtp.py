from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, cast

import pytest
from ds4py._native.fake import FAKE_EOS
from ds4py._native.fake_chat import tokenize_rendered
from ds4py.engine.events import ToolCalls

from satyrn_agent.capabilities.think_budget import THINKING_BUDGET_CLOSE
from satyrn_agent.dflash import DFlashMetrics
from satyrn_agent.errors import DFlashError
from satyrn_agent.mtp import MTPMetrics
from tests.e2e.model_free._runner import run_scenario
from tests.e2e.scenarios._generated.scenario_types import Scenario


def _empty_expect(**overrides: Any) -> dict[str, Any]:
    expect: dict[str, Any] = {
        "reason": None,
        "token_ids": [],
        "native_position": 0,
        "rng": 1,
        "metrics": {
            "committed_blocks": 0,
            "drafts_offered": 0,
            "drafts_accepted": 0,
            "replacement_anchors": 0,
            "discarded_tails": 0,
        },
        "metadata": [],
        "event_types": [],
    }
    expect.update(overrides)
    return expect


def _scenario(
    *,
    script: list[int],
    drafts: list[list[int]],
    max_tokens: int = 16,
    config: dict[str, Any] | None = None,
    round_extra: dict[str, Any] | None = None,
    native_extra: dict[str, Any] | None = None,
    backend: str = "metal",
    tools: list[dict[str, Any]] | None = None,
    mode: str = "raw",
    rounds: int = 1,
    think: int | None = None,
) -> Scenario:
    native: dict[str, Any] = {
        "script": script,
        "calls": [{"op": "mtp_draft", "tokens": tokens} for tokens in drafts],
        "model_family": "bonsai25",
        "has_builtin_mtp": True,
        "mtp_verify_rows": 2,
    }
    if native_extra is not None:
        native.update(native_extra)
    expect = _empty_expect()
    expect.update((round_extra or {}).pop("expect", {}) if round_extra is not None else {})
    round: dict[str, Any] = {
        "prompt": "test",
        "max_tokens": max_tokens,
        "mode": mode,
        "expect": expect,
    }
    if tools is not None:
        round["tools"] = tools
    round.update(round_extra or {})
    document: dict[str, Any] = {
        "version": 1,
        "id": "mtp-test",
        "backend": backend,
        "native": native,
        "config": {"mtp": "auto"} if config is None else config,
        "rounds": [copy.deepcopy(round) for _ in range(rounds)],
        "expected_branches": [],
    }
    if think is not None:
        document["think"] = think
    return cast("Scenario", document)


def test_full_acceptance_publishes_drafted_rows_and_metrics() -> None:
    scenario = _scenario(script=[11, 12, 13, 14, 0], drafts=[[12], [14]])

    result = run_scenario(scenario)

    round = result.rounds[0]
    assert round.error is None
    assert round.token_ids == (11, 12, 13, 14)
    assert round.reason == "stop_token"
    assert round.mtp_metrics == MTPMetrics(committed_blocks=2, drafts_offered=2, drafts_accepted=2)
    assert round.mtp_metrics.acceptance_rate == 1.0
    assert round.metrics == DFlashMetrics()
    assert {"mtp-step", "mtp_draft", "mtp_verify", "mtp_select", "mtp_commit"} <= result.reached_branches
    assert "plain-step" not in result.reached_branches


def test_partial_acceptance_discards_the_tail_and_commits_replacement_next() -> None:
    scenario = _scenario(script=[11, 20, 21, 0], drafts=[[12], [21]])

    result = run_scenario(scenario)

    round = result.rounds[0]
    assert round.error is None
    assert round.token_ids == (11, 20, 21)
    assert round.mtp_metrics == MTPMetrics(committed_blocks=2, drafts_offered=2, drafts_accepted=1, discarded_tails=1)
    assert {"partial-acceptance", "discarded-tail"} <= result.reached_branches


def test_zero_draft_block_publishes_only_the_anchor() -> None:
    scenario = _scenario(script=[11, 12, 0], drafts=[[], []])

    result = run_scenario(scenario)

    round = result.rounds[0]
    assert round.token_ids == (11, 12)
    assert round.mtp_metrics == MTPMetrics(committed_blocks=2, drafts_offered=0, drafts_accepted=0)
    assert round.mtp_metrics.acceptance_rate == 0.0
    assert "zero-drafts" in result.reached_branches


def test_max_tokens_stop_after_anchor_commits_only_the_anchor() -> None:
    scenario = _scenario(script=[11, 12], drafts=[[12]], max_tokens=1)

    result = run_scenario(scenario)

    round = result.rounds[0]
    assert round.token_ids == (11,)
    assert round.reason == "max_tokens"
    assert round.mtp_metrics == MTPMetrics(committed_blocks=1)
    assert "max_tokens" in result.reached_branches


def test_stop_token_as_the_anchor_ends_without_committing() -> None:
    scenario = _scenario(script=[0], drafts=[])

    result = run_scenario(scenario)

    round = result.rounds[0]
    assert round.token_ids == ()
    assert round.reason == "stop_token"
    assert round.mtp_metrics == MTPMetrics()
    assert "stop_token" in result.reached_branches


def test_cancellation_after_the_anchor_stage_finishes_interrupted() -> None:
    scenario = _scenario(script=[11, 12], drafts=[[12]], round_extra={"cancel_after_accept": 1})

    result = run_scenario(scenario)

    round = result.rounds[0]
    assert round.token_ids == (11,)
    assert round.reason == "interrupted"
    assert round.mtp_metrics == MTPMetrics(committed_blocks=1)
    assert "interrupted" in result.reached_branches


def test_cancellation_at_row_select_discards_the_draft() -> None:
    scenario = _scenario(script=[11, 12], drafts=[[12]], round_extra={"cancel_after_samples": -1})

    result = run_scenario(scenario)

    round = result.rounds[0]
    assert round.token_ids == (11,)
    assert round.reason == "interrupted"
    assert round.mtp_metrics == MTPMetrics(committed_blocks=1, drafts_offered=1, discarded_tails=1)


def test_draft_failure_discards_the_staged_anchor_and_poisons() -> None:
    scenario = _scenario(
        script=[11, 12],
        drafts=[],
        rounds=2,
        native_extra={"calls": [{"op": "mtp_draft", "error": "draft failed"}]},
    )

    result = run_scenario(scenario)

    round = result.rounds[0]
    assert isinstance(round.error, DFlashError)
    assert round.token_ids == ()
    assert round.transcript == (1,)
    assert type(result.rounds[1].error).__name__ == "WorkerPoisonedError"
    assert {"native-error", "poison"} <= result.reached_branches


def test_commit_failure_poisons_without_publishing() -> None:
    scenario = _scenario(
        script=[11, 12],
        drafts=[[12]],
        native_extra={"calls": [{"op": "mtp_draft", "tokens": [12]}, {"op": "mtp_commit", "error": "commit failed"}]},
    )

    result = run_scenario(scenario)

    round = result.rounds[0]
    assert isinstance(round.error, DFlashError)
    assert round.token_ids == ()
    assert "native-error" in result.reached_branches


def test_select_failure_publishes_the_anchor_then_poisons() -> None:
    scenario = _scenario(
        script=[11, 12],
        drafts=[[12]],
        native_extra={"calls": [{"op": "mtp_draft", "tokens": [12]}, {"op": "mtp_select", "error": "select failed"}]},
    )

    result = run_scenario(scenario)

    round = result.rounds[0]
    assert isinstance(round.error, DFlashError)
    assert round.token_ids == (11,)
    assert round.mtp_metrics == MTPMetrics(committed_blocks=1, drafts_offered=1, discarded_tails=1)


def test_hooks_observe_every_anchor_and_row_sample() -> None:
    scenario = _scenario(
        script=[11, 12, 13, 0],
        drafts=[[12], [13]],
        round_extra={"expect": {"metadata": [{"position": 0, "think_tokens": 0, "sampled_tokens": []}]}},
    )

    result = run_scenario(scenario)

    round = result.rounds[0]
    assert len(round.metadata) == 4
    assert [item.sampled_tokens for item in round.metadata] == [(), (11,), (11, 12), (11, 12, 13)]
    assert "metadata" in result.reached_branches


def test_finish_interrupted_from_a_row_restores_the_pending_anchor() -> None:
    scenario = _scenario(
        script=[11, 12, 13],
        drafts=[[12]],
        round_extra={"finish_at": 2, "finish_reason": "interrupted"},
    )

    result = run_scenario(scenario)

    round = result.rounds[0]
    assert round.reason == "interrupted"
    assert round.token_ids == (11,)
    assert round.mtp_metrics == MTPMetrics(committed_blocks=1, drafts_offered=1, drafts_accepted=1)


def test_finish_before_the_loop_emits_only_the_reason() -> None:
    scenario = _scenario(script=[11], drafts=[], round_extra={"finish_at": 0, "finish_reason": "interrupted"})

    result = run_scenario(scenario)

    round = result.rounds[0]
    assert round.reason == "interrupted"
    assert round.token_ids == ()
    assert round.mtp_metrics == MTPMetrics()


def test_tool_call_parser_completion_commits_the_staged_block() -> None:
    source = json.loads((Path(__file__).parents[1] / "scenarios" / "dflash-tool-close.json").read_text())
    tokens = source["native"]["script"]
    scenario = _scenario(
        script=tokens,
        drafts=[[token] for token in tokens[1::2]],
        mode="chat",
        tools=source["rounds"][0]["tools"],
        max_tokens=100,
        think=0,
        config={
            "mtp": "auto",
            "sampling": {"temperature": 0.0, "top_k": 0, "top_p": 0.0, "min_p": 0.0},
        },
        native_extra={"calls": [{"op": "mtp_draft", "tokens": [token]} for token in tokens[1::2]]},
    )

    result = run_scenario(scenario)

    round = result.rounds[0]
    assert round.error is None
    assert round.reason == "tool_call_complete"
    assert round.token_ids == tuple(tokens)
    assert round.mtp_metrics.drafts_accepted > 0


def test_bonsai_sampling_defaults_are_visible_to_mtp_metadata_hooks() -> None:
    scenario = _scenario(
        script=[11, 12, 0],
        drafts=[[12]],
        round_extra={"expect": {"metadata": [{"position": 0, "think_tokens": 0, "sampled_tokens": []}]}},
        native_extra={
            "sampling_defaults": {"temperature": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.0},
        },
    )

    result = run_scenario(scenario)

    policy = result.rounds[0].sampling
    assert policy.temperature == pytest.approx(1.0)
    assert policy.top_k == 20
    assert policy.top_p == pytest.approx(0.95)
    assert policy.min_p == pytest.approx(0.0)
    assert result.rounds[0].metadata


def test_native_draft_count_beyond_the_maximum_is_an_error() -> None:
    scenario = _scenario(
        script=[11, 12],
        drafts=[],
        native_extra={"calls": [{"op": "mtp_draft", "tokens": [12], "count": 2}]},
    )

    result = run_scenario(scenario)

    assert isinstance(result.rounds[0].error, DFlashError)
    assert "invalid draft count" in str(result.rounds[0].error)


def test_bonsai_live_corpus_targets_match_the_reference_contract() -> None:
    from tests.e2e.bonsai25.corpus import load_bonsai_corpus, load_reference

    corpus = load_bonsai_corpus()
    reference = load_reference()

    assert set(corpus["targets"]) == {"metal", "cuda"}
    for role in ("metal", "cuda"):
        target = corpus["targets"][role]
        expected = reference["models"][role]["target"]
        assert target["architecture"] == "bonsai25"
        assert target["quantization"] == expected["quantization"]
        assert target["path_env"] == expected["path_env"]
        assert target["sha256"] == expected["sha256"]
        assert target["sampling_defaults"] == expected["sampling_defaults"]


def test_bonsai_live_corpus_cases_are_named_and_nonempty() -> None:
    from tests.e2e.bonsai25.corpus import load_bonsai_corpus

    cases = load_bonsai_corpus()["cases"]

    assert {case["name"] for case in cases} == {"ordinary", "xhigh", "medium", "native-tool", "multi-turn"}
    assert all(case["prompt"] for case in cases)


@pytest.mark.parametrize("mutation", ["missing-cuda", "bad-sha", "bad-quantization", "bad-case"])
def test_invalid_bonsai_live_corpus_is_rejected(tmp_path: Path, mutation: str) -> None:
    from tests.e2e.bonsai25.corpus import load_bonsai_corpus

    document = json.loads((Path(__file__).parents[1] / "bonsai25" / "corpus.json").read_text())
    if mutation == "missing-cuda":
        del document["targets"]["cuda"]
    elif mutation == "bad-sha":
        document["targets"]["metal"]["sha256"] = "0" * 63
    elif mutation == "bad-quantization":
        document["targets"]["cuda"]["quantization"] = "Q4_0"
    else:
        document["cases"][0]["max_tokens"] = 0
    path = tmp_path / "corpus.json"
    path.write_text(json.dumps(document))

    with pytest.raises(ValueError, match=r"invalid Bonsai 2\.5 live corpus"):
        load_bonsai_corpus(path)


def test_cancellation_restores_the_rng_from_before_the_row_sample() -> None:
    anchor_only = _scenario(script=[11, 12], drafts=[[12]], max_tokens=1)
    cancelled = _scenario(
        script=[11, 12],
        drafts=[[12]],
        round_extra={"cancel_after_samples": -1},
    )

    anchor_result = run_scenario(anchor_only)
    cancelled_result = run_scenario(cancelled)

    assert cancelled_result.rounds[0].reason == "interrupted"
    assert cancelled_result.rounds[0].rng == anchor_result.rounds[0].rng


def test_explicit_bonsai_sampling_overrides_reach_mtp_metadata_hooks() -> None:
    scenario = _scenario(
        script=[11, 12, 0],
        drafts=[[12]],
        config={
            "mtp": "auto",
            "sampling": {"temperature": 0.25, "top_k": 7, "top_p": 0.8, "min_p": 0.05},
        },
        round_extra={"expect": {"metadata": [{"position": 0, "think_tokens": 0, "sampled_tokens": []}]}},
    )

    result = run_scenario(scenario)

    policy = result.rounds[0].sampling
    assert policy.temperature == pytest.approx(0.25)
    assert policy.top_k == 7
    assert policy.top_p == pytest.approx(0.8)
    assert result.rounds[0].metadata


def test_mtp_snapshot_parity_restores_state_and_preserves_mtp_metrics() -> None:
    scenario = _scenario(script=[11, 12, 0], drafts=[[12]], mode="chat")
    scenario["snapshot_parity"] = True
    scenario["rounds"] = [copy.deepcopy(scenario["rounds"][0]) for _ in range(2)]

    result = run_scenario(scenario)

    serial, speculative = result.rounds
    assert serial.token_ids == speculative.token_ids == (11, 12)
    assert serial.reason == speculative.reason == "stop_token"
    assert serial.rng == speculative.rng
    assert serial.mtp_metrics == MTPMetrics()
    assert speculative.mtp_metrics == MTPMetrics(committed_blocks=1, drafts_offered=1, drafts_accepted=1)
    assert {"mtp-step", "mtp_draft", "mtp_verify", "mtp_select", "mtp_commit"} <= result.reached_branches


def test_tool_call_parser_commits_after_discarding_a_rejected_draft() -> None:
    source = json.loads((Path(__file__).parents[1] / "scenarios" / "dflash-tool-close.json").read_text())
    tool_tokens = cast("list[int]", source["native"]["script"])
    script = [*tool_tokens, FAKE_EOS]
    drafts = [[script[1]], [999], *[[token] for token in script[4:-1:2]]]
    scenario = _scenario(
        script=script,
        drafts=drafts,
        mode="chat",
        tools=source["rounds"][0]["tools"],
        max_tokens=100,
        think=0,
        config={
            "mtp": "auto",
            "sampling": {"temperature": 0.0, "top_k": 0, "top_p": 0.0, "min_p": 0.0},
        },
    )

    result = run_scenario(scenario)

    round = result.rounds[0]
    assert round.error is None
    assert round.reason == "tool_call_complete"
    assert round.token_ids == tuple(tool_tokens)
    assert round.mtp_metrics.discarded_tails == 1
    assert round.mtp_metrics.drafts_accepted > 0
    assert any(isinstance(event, ToolCalls) for event in round.events)
    assert {"partial-acceptance", "discarded-tail"} <= result.reached_branches


def test_mtp_think_budget_forces_the_closing_sequence_before_stopping() -> None:
    close_tokens = tuple(tokenize_rendered(THINKING_BUDGET_CLOSE))
    first = tokenize_rendered("a")[0]
    scenario = _scenario(
        script=[first, FAKE_EOS],
        drafts=[],
        mode="chat",
        max_tokens=len(close_tokens) + 2,
        config={
            "mtp": "auto",
            "think_budget": {"max_tokens": 1, "bias": 2.0, "close": "force"},
        },
        native_extra={"end_think_tokens": [267]},
    )

    result = run_scenario(scenario)

    round = result.rounds[0]
    assert round.error is None
    assert round.token_ids == (first, *close_tokens)
    assert round.reason == "stop_token"
    assert round.mtp_metrics.committed_blocks > 0
