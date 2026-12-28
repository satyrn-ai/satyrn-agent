"""Run capped follow-up prompts after an incomplete finish."""

from __future__ import annotations

import asyncio
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Sequence

    from ds4py.engine.lifecycle import SessionEvent
    from ds4py.runtime import AgentRuntime

CONTINUE_PROMPT = "Continue."
SKIP_QUESTIONS_PROMPT = "Skip the questions; the task requirements have the decisions. Continue and complete the task."

EMPTY_REPLY_CONTINUES = 3
REFUSED_FINISH_CONTINUES = 1
QUESTION_SKIPS = 1

type ReplyClass = Literal["complete", "empty_reply", "refused_finish", "question"]


@dataclass(frozen=True, slots=True)
class CompletionFollowupPolicy:
    """The fixed cap for each completion follow-up reason."""

    empty_reply_continues: int = EMPTY_REPLY_CONTINUES
    refused_finish_continues: int = REFUSED_FINISH_CONTINUES
    question_skips: int = QUESTION_SKIPS
    continue_prompt: str = CONTINUE_PROMPT
    skip_questions_prompt: str = SKIP_QUESTIONS_PROMPT

    def payload(self) -> dict[str, object]:
        """Return the complete configuration identity for these follow-ups."""
        return {
            "empty_reply_continues": self.empty_reply_continues,
            "refused_finish_continues": self.refused_finish_continues,
            "question_skips": self.question_skips,
            "continue_prompt": self.continue_prompt,
            "skip_questions_prompt": self.skip_questions_prompt,
        }


DEFAULT_POLICY = CompletionFollowupPolicy()


def completion_followups_payload() -> dict[str, object]:
    """Return the default policy payload for runtime configuration evidence."""
    return DEFAULT_POLICY.payload()


def classify_reply(output: str, *, refused_finish: bool = False) -> ReplyClass:
    """Classify one reply for the fixed completion follow-up rule."""
    if refused_finish:
        return "refused_finish"
    text = output.strip()
    if not text or text.startswith(('{"name"', "<tool_call")):
        return "empty_reply"
    if text.endswith("?"):
        return "question"
    return "complete"


@dataclass(slots=True)
class FollowupBudget:
    """Count the follow-ups sent for one base prompt."""

    empty_reply: int = 0
    refused_finish: int = 0
    question: int = 0

    def next_prompt(
        self,
        reason: ReplyClass,
        policy: CompletionFollowupPolicy = DEFAULT_POLICY,
    ) -> tuple[str, int] | None:
        """Return the next prompt and its one-based count, or None at the cap."""
        if reason == "empty_reply" and self.empty_reply < policy.empty_reply_continues:
            self.empty_reply += 1
            return policy.continue_prompt, self.empty_reply
        if reason == "refused_finish" and self.refused_finish < policy.refused_finish_continues:
            self.refused_finish += 1
            return policy.continue_prompt, self.refused_finish
        if reason == "question" and self.question < policy.question_skips:
            self.question += 1
            return policy.skip_questions_prompt, self.question
        return None


def _emit(runtime: AgentRuntime, kind: str, **payload: object) -> None:
    runtime.model.session.emit(kind, **payload)


@contextmanager
def _listen_for_refused_finish(runtime: AgentRuntime, state: dict[str, bool]) -> Generator[None]:
    def listen(event: SessionEvent) -> None:
        if event.kind == "finish_refused":
            state["refused"] = True

    unsubscribe: Callable[[], None] = runtime.on_event(listen, kinds={"finish_refused"})
    try:
        yield
    finally:
        unsubscribe()


async def _run_prompt_once(runtime: AgentRuntime, prompt: str, *, program: str) -> tuple[int, str]:
    code = 0
    output = ""
    try:
        runtime.refresh_context_paging()
        try:
            result = await runtime.run(prompt)
        except asyncio.CancelledError, KeyboardInterrupt:
            code = 130
            print(f"{program}: interrupted", file=sys.stderr)
        except Exception as error:  # noqa: BLE001 - Match ds4-py non-interactive failure handling.
            code = 1
            print(f"{program}: {error}", file=sys.stderr)
        else:
            output = str(result.output)
            try:
                print(output, file=sys.stdout)
            except asyncio.CancelledError, KeyboardInterrupt:
                code = 130
                print(f"{program}: output interrupted", file=sys.stderr)
            except Exception as error:  # noqa: BLE001 - Report an output write failure.
                code = 1
                print(f"{program}: output failed: {error}", file=sys.stderr)
    finally:
        try:
            await runtime.save()
        except asyncio.CancelledError, KeyboardInterrupt:
            if code == 0:
                code = 130
            print(f"{program}: save interrupted", file=sys.stderr)
        except Exception as error:  # noqa: BLE001 - Report a save failure and keep the exit code.
            code = 1
            print(f"{program}: save failed: {error}", file=sys.stderr)
    return code, output


async def _run_one_prompt(
    runtime: AgentRuntime,
    prompt: str,
    *,
    program: str,
    policy: CompletionFollowupPolicy,
) -> int:
    budget = FollowupBudget()
    current = prompt
    while True:
        refused = {"refused": False}
        with _listen_for_refused_finish(runtime, refused):
            code, output = await _run_prompt_once(runtime, current, program=program)
        if code != 0:
            return code
        reason = classify_reply(output, refused_finish=refused["refused"])
        _emit(runtime, "completion_check", reason=reason)
        decision = budget.next_prompt(reason, policy)
        if decision is None:
            return 0
        followup_prompt, count = decision
        _emit(
            runtime,
            "completion_followup",
            reason=reason,
            prompt=followup_prompt,
            count=count,
        )
        current = followup_prompt


async def run_with_completion_followups(
    runtime: AgentRuntime,
    prompts: Sequence[str],
    *,
    program: str,
    policy: CompletionFollowupPolicy = DEFAULT_POLICY,
) -> int:
    """Run ordered prompts with the fixed capped completion follow-up rule."""
    code = 0
    for prompt in prompts:
        code = await _run_one_prompt(runtime, prompt, program=program, policy=policy)
        if code != 0:
            break
    return code
