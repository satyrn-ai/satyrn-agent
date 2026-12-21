import json
import os
import threading
from pathlib import Path
from typing import Any, cast

from ds4py.pax_plugin import DS4Plugin
from pydantic_ai_pax.commands import Command

import satyrn_agent
import satyrn_agent.cli
from satyrn_agent.controller import RuntimeController
from satyrn_agent.engine import SatyrnEngine
from tests.e2e.model_free._harness import native_for_dflash

_events = Path(os.environ["SATYRN_TEST_PAX_EVENTS"])


def record(event: str, **fields: Any) -> None:
    with _events.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"event": event, **fields}, default=str) + "\n")


_native = native_for_dflash("thought</think>pax child answer")
_native.config["has_reasoning_effort"] = True
_native.cancel_event = threading.Event()
_real_open = satyrn_agent.open


def open_fake(model: str | Path = "ds4flash.gguf", **kwargs: Any) -> Any:
    config = kwargs["config"]
    budget = config.think_budget
    record(
        "open",
        model=str(model),
        ctx=kwargs["ctx"],
        backend=kwargs["backend"],
        think=kwargs["think"],
        seed=kwargs["seed"],
        interactive=kwargs["interactive"],
        config={
            "dflash": config.dflash.value,
            "drafter_path": None if config.drafter_path is None else str(config.drafter_path),
            "draft_tokens": config.draft_tokens,
            "think_budget": None
            if budget is None
            else {
                "max_tokens": budget.max_tokens,
                "bias": budget.bias,
                "close": budget.close.value,
                "until_first_write": budget.until_first_write,
            },
            "mtp": config.mtp.value,
            "builtin_mtp_draft_tokens": config.builtin_mtp_draft_tokens,
            "mtp_p_min": config.mtp_p_min,
            "reasoning_effort": None if config.reasoning_effort is None else config.reasoning_effort.value,
            "sampling": {
                "temperature": config.sampling.temperature,
                "top_k": config.sampling.top_k,
                "top_p": config.sampling.top_p,
                "min_p": config.sampling.min_p,
            },
        },
    )
    return _real_open(model, native=_native, cancel=_native.cancel_event, **kwargs)


cast("Any", satyrn_agent.cli).open_satyrn = open_fake
_real_session = SatyrnEngine.session


def configured_session(self: Any) -> Any:
    session = _real_session(self)
    if os.environ.get("SATYRN_TEST_PAX_LIFECYCLE") == "1":
        _controllers.append(self.controller)
    record(
        "session",
        dflash=self.controller.status_text(),
        mtp=self.controller.mtp_status_text(),
        think=self.controller.set_think_budget(),
    )
    return session


cast("Any", SatyrnEngine).session = configured_session
_controllers: list[Any] = []
_lifecycle_state = {"seeded": False}
_real_before = RuntimeController.before_identity_change
_real_after = RuntimeController.after_identity_change


def before_identity(self: Any) -> Any:
    record("before-identity")
    return _real_before(self)


def after_identity(self: Any) -> Any:
    result = _real_after(self)
    if os.environ.get("SATYRN_TEST_PAX_LIFECYCLE") == "1" and not _lifecycle_state["seeded"]:
        self.state.recorder.committed(16, 10, replacement=False, discarded=6)
        self.state.mtp_recorder.committed(8, 4, replacement=False, discarded=4)
        _lifecycle_state["seeded"] = True
    record(
        "after-identity",
        dflash=self.status_text(),
        think=self.set_think_budget(),
    )
    return result


cast("Any", RuntimeController).before_identity_change = before_identity
cast("Any", RuntimeController).after_identity_change = after_identity
_real_get_commands = DS4Plugin.get_commands


def get_commands(self: Any) -> Any:
    commands = _real_get_commands(self)
    if os.environ.get("SATYRN_TEST_PAX_LIFECYCLE") == "1":

        async def lifecycle(args: list[str]) -> str:
            operation = args[0]
            conversation = self.host.conversation
            if operation == "fork-full":
                await conversation.fork()
            elif operation == "fork-truncated":
                await conversation.fork(message_count=int(args[1]))
            elif operation == "clear":
                await conversation.clear()
            elif operation == "resume":
                await conversation.resume(args[1])
            else:
                raise ValueError(operation)
            controller = _controllers[-1]
            record(
                "lifecycle",
                operation=operation,
                conversation_id=conversation.conversation_id,
                message_count=len(conversation.messages),
                dflash=controller.status_text(),
                mtp=controller.mtp_status_text(),
                think=controller.set_think_budget(),
            )
            return f"lifecycle {operation} {conversation.conversation_id}"

        commands = (
            *commands,
            Command(name="satyrn-test", description="Drive the real lifecycle for this test", handler=lifecycle),
        )
    record(
        "contributions",
        commands=[command.name for command in commands],
        status=[segment() for segment in self.get_status_segments()],
    )
    return commands


cast("Any", DS4Plugin).get_commands = get_commands
_real_turn_end = DS4Plugin.on_turn_end


async def turn_end(self: Any, event: Any) -> Any:
    result = await _real_turn_end(self, event)
    if os.environ.get("SATYRN_TEST_PAX_LIFECYCLE") == "1":
        controller = _controllers[-1]
        record(
            "turn",
            conversation_id=self.host.conversation.conversation_id,
            message_count=len(self.host.conversation.messages),
            dflash=controller.status_text(),
            mtp=controller.mtp_status_text(),
            think=controller.set_think_budget(),
        )
    return result


cast("Any", DS4Plugin).on_turn_end = turn_end
_real_conversation_changed = DS4Plugin.on_conversation_changed


async def conversation_changed(self: Any, event: Any) -> Any:
    result = await _real_conversation_changed(self, event)
    if os.environ.get("SATYRN_TEST_PAX_LIFECYCLE") == "1":
        record("conversation", operation=event.reason, fork_kind=event.fork_kind, title=event.title)
    return result


cast("Any", DS4Plugin).on_conversation_changed = conversation_changed
