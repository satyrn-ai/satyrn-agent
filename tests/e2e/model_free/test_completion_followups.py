from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, cast

import pytest
from ds4py import agent_cli

from satyrn_agent.capabilities.minimum_remediations import RuntimeInputs
from satyrn_agent.cli import SatyrnAgentExtension, main
from satyrn_agent.completion_followups import (
    CONTINUE_PROMPT,
    SKIP_QUESTIONS_PROMPT,
    FollowupBudget,
    classify_reply,
    completion_followups_payload,
    run_with_completion_followups,
)
from tests.e2e.model_free._harness import native_for, native_for_rounds, open_harness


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


@pytest.mark.parametrize(
    ("output", "refused", "expected"),
    [
        ("", False, "empty_reply"),
        ("   \n", False, "empty_reply"),
        ('{"name": "write_file"}', False, "empty_reply"),
        ("<tool_call>write</tool_call>", False, "empty_reply"),
        ("Which phase should I do?", False, "question"),
        ("Done.", False, "complete"),
        ("Done.", True, "refused_finish"),
        ("", True, "refused_finish"),
    ],
)
def test_classify_reply_matches_the_fixed_rule(output: str, refused: bool, expected: str) -> None:
    assert classify_reply(output, refused_finish=refused) == expected


def test_followup_budget_caps_each_reason() -> None:
    budget = FollowupBudget()

    assert [budget.next_prompt("empty_reply") for _ in range(3)] == [
        (CONTINUE_PROMPT, 1),
        (CONTINUE_PROMPT, 2),
        (CONTINUE_PROMPT, 3),
    ]
    assert budget.next_prompt("empty_reply") is None
    assert budget.next_prompt("refused_finish") == (CONTINUE_PROMPT, 1)
    assert budget.next_prompt("refused_finish") is None
    assert budget.next_prompt("question") == (SKIP_QUESTIONS_PROMPT, 1)
    assert budget.next_prompt("question") is None
    assert budget.next_prompt("complete") is None


def test_completion_followups_default_to_off(tmp_path: Path) -> None:
    assert _resolve_inputs(tmp_path, []).completion_followups is False
    assert _resolve_inputs(tmp_path, ["--completion-followups"]).completion_followups is True


def test_default_configuration_event_omits_completion_followups(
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
    assert "completion_followups" not in _configuration(tmp_path)


def test_completion_followups_configuration_reports_the_caps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with open_harness(
        tmp_path,
        native_for("answer"),
        [
            "--dflash",
            "off",
            "--nothink",
            "--no-context-files",
            "--no-skills",
            "--completion-followups",
        ],
        monkeypatch,
    ):
        pass
    assert _configuration(tmp_path)["completion_followups"] == completion_followups_payload()


class _FakeSession:
    def __init__(self) -> None:
        self.events: list[dict[str, object]] = []

    def emit(self, kind: str, **payload: object) -> None:
        self.events.append({"kind": kind, "payload": payload})


class _FakeModel:
    def __init__(self) -> None:
        self.session = _FakeSession()


class _FakeResult:
    def __init__(self, output: str) -> None:
        self.output = output


class _FakeRuntime:
    def __init__(self, replies: list[str], *, refuse_first: bool = False) -> None:
        self.model = _FakeModel()
        self.replies = replies
        self.refuse_first = refuse_first
        self.prompts: list[str] = []
        self.listeners: list[Any] = []
        self.saved = 0

    def refresh_context_paging(self) -> None:
        pass

    def on_event(self, listener: Any, *, kinds: set[str] | None = None) -> Any:
        del kinds
        self.listeners.append(listener)

        def unsubscribe() -> None:
            if listener in self.listeners:
                self.listeners.remove(listener)

        return unsubscribe

    async def run(self, prompt: str) -> _FakeResult:
        self.prompts.append(prompt)
        reply = self.replies.pop(0)
        if self.refuse_first and len(self.prompts) == 1:
            for listener in list(self.listeners):
                listener(type("Event", (), {"kind": "finish_refused"})())
        return _FakeResult(reply)

    async def save(self) -> None:
        self.saved += 1


def test_refused_finish_sends_one_continue_prompt() -> None:
    runtime = _FakeRuntime(["", "All done."], refuse_first=True)

    code = asyncio.run(
        run_with_completion_followups(
            cast("Any", runtime),
            ("task",),
            program="satyrn-agent",
        )
    )

    assert code == 0
    assert runtime.prompts == ["task", CONTINUE_PROMPT]
    assert runtime.model.session.events == [
        {"kind": "completion_check", "payload": {"reason": "refused_finish"}},
        {
            "kind": "completion_followup",
            "payload": {
                "reason": "refused_finish",
                "prompt": CONTINUE_PROMPT,
                "count": 1,
            },
        },
        {"kind": "completion_check", "payload": {"reason": "complete"}},
    ]


def test_cli_question_gets_one_skip_prompt_and_records_events(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import satyrn_agent

    native = native_for_rounds("Which phase?", "Done.")
    opened: list[object] = []

    def open_engine(model: str | Path = "ds4flash.gguf", **kwargs: Any) -> satyrn_agent.SatyrnEngine:
        opened.append(model)
        return satyrn_agent.open(model, native=native, **kwargs)

    extension = SatyrnAgentExtension(open_engine=open_engine)
    monkeypatch.setenv("DS4PY_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)

    code = main(
        [
            "--non-interactive",
            "--prompt",
            "task",
            "--dflash",
            "off",
            "--nothink",
            "--no-context-files",
            "--no-skills",
            "--completion-followups",
        ],
        extension=extension,
    )

    assert code == 0
    assert opened
    output = capsys.readouterr().out
    assert "Which phase?" in output
    assert "Done." in output
    records = _event_logs(tmp_path)
    checks = [
        cast("dict[str, object]", record["payload"]) for record in records if record["kind"] == "completion_check"
    ]
    followups = [
        cast("dict[str, object]", record["payload"]) for record in records if record["kind"] == "completion_followup"
    ]
    assert checks == [{"reason": "question"}, {"reason": "complete"}]
    assert followups == [{"reason": "question", "prompt": SKIP_QUESTIONS_PROMPT, "count": 1}]


def test_empty_replies_continue_at_most_three_times() -> None:
    runtime = _FakeRuntime(["", "", "", ""])

    code = asyncio.run(
        run_with_completion_followups(
            cast("Any", runtime),
            ("task",),
            program="satyrn-agent",
        )
    )

    assert code == 0
    assert runtime.prompts == [
        "task",
        CONTINUE_PROMPT,
        CONTINUE_PROMPT,
        CONTINUE_PROMPT,
    ]
    followups = [event for event in runtime.model.session.events if event["kind"] == "completion_followup"]
    assert len(followups) == 3
    assert [cast("dict[str, object]", event["payload"])["count"] for event in followups] == [
        1,
        2,
        3,
    ]
