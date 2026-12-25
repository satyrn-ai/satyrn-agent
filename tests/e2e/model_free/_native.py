"""Deterministic optional bindings over ds4-py's real fake worker/session."""

from __future__ import annotations

import ctypes as C
import threading
from collections.abc import Sequence
from typing import Any, BinaryIO, override

from ds4py._native.fake import FakeEngine, FakeNative, FakeSession
from ds4py._native.fake_chat import VOCAB_SIZE
from ds4py._native.protocol import EngineInfo

from satyrn_agent.errors import DFlashError
from tests.e2e.scenarios._generated.scenario_types import Native, NativeCall

_OPERATIONS = (
    "draft",
    "verify",
    "select",
    "commit",
    "eval",
    "sample",
    "mode",
    "has_dflash",
    "verify_rows",
    "sampling_defaults",
    "model_family",
    "has_builtin_mtp",
    "has_reasoning_effort",
    "device_compute_capability",
    "mtp_verify_rows",
    "configure_mtp",
    "mtp_draft",
    "mtp_verify",
    "mtp_select",
    "mtp_commit",
    "mtp_metrics",
)
_MODEL_VARIANTS = {"qwen4_35b": 7, "qwen35": 8, "bonsai25": 9, "bonsai2_9b": 10}


class ScenarioFakeNative(FakeNative):
    backend = "metal"

    def __init__(self, config: Native, backend: str = "metal") -> None:
        self.config = config
        self.backend = backend
        self.sessions: dict[int, FakeSession] = {}
        self.responses = {name: [call for call in config["calls"] if call["op"] == name] for name in _OPERATIONS}
        self.last_anchor = 0
        self.last_drafts: list[int] = []
        self.operations: list[str] = []
        self.call_log: list[dict[str, object]] = []
        self.draft_results: list[int] = []
        self.verify_open = False
        self.sample_count = 0
        self.current_token = 0
        self.cancel_after_samples: int | None = None
        self.cancel_event: threading.Event | None = None
        self.sample_started: threading.Event | None = None
        self.sample_release: threading.Event | None = None
        self.verify_modes: list[int] = []
        self.verify_mode = 0
        self.mtp_configures: list[tuple[int, int, float]] = []
        self.mpp_rounded_calls: list[int] = []
        self.mpp_rounded_override: int | None = None
        self.mpp_rounded_refused = False
        self.payload_load_error: Exception | None = None
        super().__init__(
            script=self._next_token,
            absent=self.config.get("missing", set()),
            info=EngineInfo(
                "scenario",
                0,
                "qwen",
                False,
                False,
                True,
                False,
                0,
                7,
                VOCAB_SIZE,
                is_qwen4_35b=config.get("model_family") == "qwen4_35b",
                has_qwen4_sampling_defaults=True,
                has_speculative=config.get("model_family") == "qwen4_35b",
            ),
        )
        self.payload_support = self.config.get("payload_support")
        self.bindings.update(
            {
                "ds4_engine_has_dflash": self._has_dflash,
                "ds4_engine_verify_rows": self._verify_rows,
                "ds4_session_set_verify_mode": self._set_verify_mode,
                "ds4_session_dflash_draft": self._draft,
                "ds4_session_verify": self._verify,
                "ds4_session_verify_select": self._select,
                "ds4_session_verify_commit": self._commit,
                "ds4_engine_sampling_defaults": self._sampling_defaults,
                "ds4_engine_model_variant": self._model_variant,
                "ds4_engine_has_reasoning_effort": self._has_reasoning_effort,
                "ds4_engine_device_compute_capability": self._device_compute_capability,
                "ds4_engine_has_builtin_mtp": self._has_builtin_mtp,
                "ds4_engine_builtin_mtp_verify_rows": self._mtp_verify_rows,
                "ds4_session_builtin_mtp_configure": self._configure_mtp,
                "ds4_session_builtin_mtp_draft": self._mtp_draft,
                "ds4_session_builtin_mtp_verify": self._mtp_verify,
                "ds4_session_builtin_mtp_verify_select": self._mtp_select,
                "ds4_session_builtin_mtp_verify_commit": self._mtp_commit,
                "ds4_session_builtin_mtp_metrics": self._mtp_metrics,
                "ds4_engine_set_bonsai25_mpp_rounded": self._set_mpp_rounded,
            }
        )

    @override
    def open_engine(self, config: object) -> ScenarioFakeEngine:
        return ScenarioFakeEngine(self)

    def _next_token(self, prompt: Sequence[int], generated: Sequence[int]) -> int:
        if self.sample_started is not None:
            self.sample_started.set()
        if self.sample_release is not None:
            self.sample_release.wait()
        script = self.config["script"]
        index = self.sample_count
        self.sample_count += 1
        if self.cancel_after_samples == index and self.cancel_event is not None:
            self.cancel_event.set()
        call = self._response("sample", index)
        if call is not None and (message := call.get("error")) is not None:
            raise RuntimeError(message)
        self.current_token = script[index] if index < len(script) else 0
        return self.current_token

    def session(self, raw: int) -> FakeSession:
        return self.sessions[raw]

    def reset_script(self) -> None:
        self.sample_count = 0
        self.current_token = 0
        self.last_anchor = 0
        self.last_drafts = []
        self.responses = {name: [call for call in self.config["calls"] if call["op"] == name] for name in _OPERATIONS}

    def _response(self, operation: str, index: int | None = None) -> NativeCall | None:
        responses = self.responses[operation]
        if not responses:
            return None
        if index is not None and responses[0].get("index", 0) != index:
            return None
        return responses.pop(0)

    def _has_dflash(self, raw: int) -> bool:
        call = self._response("has_dflash")
        if call is not None and (message := call.get("error")) is not None:
            raise DFlashError("ds4_engine_has_dflash", message)
        return bool(call["value"]) if call is not None and "value" in call else self.config.get("has_dflash", True)

    def _verify_rows(self, raw: int) -> int:
        call = self._response("verify_rows")
        if call is not None and (message := call.get("error")) is not None:
            raise DFlashError("ds4_engine_verify_rows", message)
        return call["value"] if call is not None and "value" in call else self.config.get("verify_rows", 8)

    def _set_verify_mode(self, raw: int, mode: int) -> int:
        self.call_log.append({"op": "mode", "mode": mode})
        self.verify_modes.append(mode)
        self.verify_mode = mode
        call = self._response("mode")
        if call is not None and (message := call.get("error")) is not None:
            raise DFlashError("ds4_session_set_verify_mode", message)
        return 0

    def _draft(self, raw: int, anchor: int, maximum: int, output: Any, error: Any, error_length: int) -> int:
        call = self._response("draft")
        if call is not None and (message := call.get("error")) is not None:
            encoded = message.encode()
            C.memmove(error, encoded, len(encoded) + 1)
            return -1
        self.operations.append("draft")
        tokens = [] if call is None else call.get("tokens", [])[:maximum]
        self.call_log.append({"op": "draft", "anchor": anchor, "maximum": maximum})
        self.draft_results.append(len(tokens))
        self.last_anchor = anchor
        self.last_drafts = list(tokens)
        for index, token in enumerate(tokens):
            output[index] = token
        return call["count"] if call is not None and "count" in call else len(tokens)

    def _verify(self, raw: int, anchor: int, drafts: Any, count: int, error: Any, error_length: int) -> int:
        self.operations.append("verify")
        call = self._response("verify")
        if call is not None and (message := call.get("error")) is not None:
            raise DFlashError("ds4_session_verify", message)
        self.last_anchor = anchor
        self.last_drafts = list(drafts[:count])
        self.call_log.append({"op": "verify", "anchor": anchor, "drafts": self.last_drafts.copy()})
        self.verify_open = True
        return call["status"] if call is not None and "status" in call else 0

    def _select(self, raw: int, row: int) -> int:
        self.operations.append("select")
        self.call_log.append({"op": "select", "row": row})
        if self.cancel_after_samples == -1 and self.cancel_event is not None:
            self.cancel_event.set()
        self.session(raw)._logits = None
        call = self._response("select")
        if call is not None and (message := call.get("error")) is not None:
            raise DFlashError("ds4_session_verify_select", message)
        return call["status"] if call is not None and "status" in call else 0

    def _eval(self, token: int) -> None:
        self.operations.append("eval")
        self.call_log.append({"op": "eval", "token": token})
        call = self._response("eval")
        if call is not None and (message := call.get("error")) is not None:
            raise RuntimeError(message)

    def _commit(self, raw: int, rows: int, error: Any, error_length: int) -> int:
        self.operations.append("commit")
        self.call_log.append({"op": "commit", "rows": rows})
        if self.cancel_after_samples == -2 and self.cancel_event is not None:
            self.cancel_event.set()
        call = self._response("commit")
        session = self.session(raw)
        side_effect = call is not None and call.get("side_effect", False)
        if call is None or call.get("error") is None or side_effect:
            session._tokens.extend([self.last_anchor, *self.last_drafts][:rows])
            session._logits = None
        if call is not None and (message := call.get("error")) is not None:
            raise DFlashError("ds4_session_verify_commit", message)
        self.verify_open = False
        return call["status"] if call is not None and "status" in call else 0

    def _model_variant(self, raw: int) -> int:
        call = self._response("model_family")
        raw_variant = (
            call.get("variant") if call is not None and call.get("variant") is not None else self.config.get("variant")
        )
        if raw_variant is not None:
            variant = int(raw_variant)
            self.call_log.append({"op": "model_family", "variant": variant})
            return variant
        family = (
            str(call.get("family"))
            if call is not None and call.get("family") is not None
            else str(self.config.get("model_family", "qwen35"))
        )
        self.call_log.append({"op": "model_family", "family": family})
        return _MODEL_VARIANTS[family]

    def _has_reasoning_effort(self, raw: int) -> bool:
        call = self._response("has_reasoning_effort")
        if call is not None and (message := call.get("error")) is not None:
            raise DFlashError("ds4_engine_has_reasoning_effort", message)
        self.call_log.append({"op": "has_reasoning_effort"})
        return (
            bool(call["value"])
            if call is not None and "value" in call
            else bool(self.config.get("has_reasoning_effort", False))
        )

    def _device_compute_capability(self, raw: int) -> int:
        call = self._response("device_compute_capability")
        if call is not None and (message := call.get("error")) is not None:
            raise DFlashError("ds4_engine_device_compute_capability", message)
        value = int(call["value"]) if call is not None and "value" in call else (86 if self.backend == "cuda" else -1)
        self.call_log.append({"op": "device_compute_capability", "value": value})
        return value

    def _set_mpp_rounded(self, raw: int, mode: int) -> int:
        self.mpp_rounded_calls.append(mode)
        if self.mpp_rounded_refused:
            return -1
        if mode < 0:
            self.mpp_rounded_override = None
            return 0
        self.mpp_rounded_override = mode
        return mode

    def _has_builtin_mtp(self, raw: int) -> bool:
        call = self._response("has_builtin_mtp")
        if call is not None and (message := call.get("error")) is not None:
            raise DFlashError("ds4_engine_has_builtin_mtp", message)
        value = (
            bool(call["value"])
            if call is not None and "value" in call
            else bool(self.config.get("has_builtin_mtp", False))
        )
        self.call_log.append({"op": "has_builtin_mtp", "value": int(value)})
        return value

    def _mtp_verify_rows(self, raw: int) -> int:
        call = self._response("mtp_verify_rows")
        if call is not None and (message := call.get("error")) is not None:
            raise DFlashError("ds4_engine_builtin_mtp_verify_rows", message)
        value = call["value"] if call is not None and "value" in call else self.config.get("mtp_verify_rows", 2)
        self.call_log.append({"op": "mtp_verify_rows", "value": value})
        return value

    def _configure_mtp(
        self, raw: int, mode: int, draft_tokens: int, p_min: float, error: Any, error_length: int
    ) -> int:
        self.mtp_configures.append((mode, draft_tokens, p_min))
        self.call_log.append({"op": "configure_mtp", "mode": mode, "draft_tokens": draft_tokens, "p_min": p_min})
        call = self._response("configure_mtp")
        if call is not None and (message := call.get("error")) is not None:
            encoded = message.encode()
            C.memmove(error, encoded, len(encoded) + 1)
            return -1
        return call["status"] if call is not None and "status" in call else 0

    def _mtp_draft(self, raw: int, anchor: int, maximum: int, output: Any, error: Any, error_length: int) -> int:
        call = self._response("mtp_draft")
        if call is not None and (message := call.get("error")) is not None:
            encoded = message.encode()
            C.memmove(error, encoded, len(encoded) + 1)
            return -1
        self.operations.append("mtp_draft")
        tokens = [] if call is None else call.get("tokens", [])[:maximum]
        self.call_log.append({"op": "mtp_draft", "anchor": anchor, "maximum": maximum})
        self.draft_results.append(len(tokens))
        self.last_anchor = anchor
        self.last_drafts = list(tokens)
        for index, token in enumerate(tokens):
            output[index] = token
        return call["count"] if call is not None and "count" in call else len(tokens)

    def _mtp_verify(self, raw: int, anchor: int, drafts: Any, count: int, error: Any, error_length: int) -> int:
        self.operations.append("mtp_verify")
        call = self._response("mtp_verify")
        if call is not None and (message := call.get("error")) is not None:
            raise DFlashError("ds4_session_builtin_mtp_verify", message)
        self.last_anchor = anchor
        self.last_drafts = list(drafts[:count])
        self.call_log.append({"op": "mtp_verify", "anchor": anchor, "drafts": self.last_drafts.copy()})
        self.verify_open = True
        return call["status"] if call is not None and "status" in call else 0

    def _mtp_select(self, raw: int, row: int) -> int:
        self.operations.append("mtp_select")
        self.call_log.append({"op": "mtp_select", "row": row})
        if self.cancel_after_samples == -1 and self.cancel_event is not None:
            self.cancel_event.set()
        self.session(raw)._logits = None
        call = self._response("mtp_select")
        if call is not None and (message := call.get("error")) is not None:
            raise DFlashError("ds4_session_builtin_mtp_verify_select", message)
        return call["status"] if call is not None and "status" in call else 0

    def _mtp_commit(self, raw: int, rows: int, error: Any, error_length: int) -> int:
        self.operations.append("mtp_commit")
        self.call_log.append({"op": "mtp_commit", "rows": rows})
        if self.cancel_after_samples == -2 and self.cancel_event is not None:
            self.cancel_event.set()
        call = self._response("mtp_commit")
        side_effect = call is not None and call.get("side_effect", False)
        if call is None or call.get("error") is None or side_effect:
            self.session(raw)._tokens.extend([self.last_anchor, *self.last_drafts][:rows])
            self.session(raw)._logits = None
        if call is not None and (message := call.get("error")) is not None:
            encoded = message.encode()
            C.memmove(error, encoded, len(encoded) + 1)
            return -1
        self.verify_open = False
        return call["status"] if call is not None and "status" in call else 0

    def _mtp_metrics(self, raw: int, committed: Any, offered: Any, accepted: Any, discarded: Any) -> int:
        call = self._response("mtp_metrics")
        if call is not None and (message := call.get("error")) is not None:
            raise DFlashError("ds4_session_builtin_mtp_metrics", message)
        values = {} if call is None else call.get("metrics", {})
        defaults = self.config.get("mtp_metrics", {})
        for pointer, name in (
            (committed, "committed_blocks"),
            (offered, "drafts_offered"),
            (accepted, "drafts_accepted"),
            (discarded, "discarded_tails"),
        ):
            C.cast(pointer, C.POINTER(C.c_uint64))[0] = int(values.get(name, defaults.get(name, 0)))
        self.call_log.append({"op": "mtp_metrics"})
        return call["status"] if call is not None and "status" in call else 0

    def _sampling_defaults(self, raw: int, temperature: Any, top_k: Any, top_p: Any, min_p: Any) -> None:
        self.call_log.append({"op": "sampling_defaults"})
        defaults = self.config.get("sampling_defaults")
        call = self._response("sampling_defaults")
        if call is not None:
            raw_values = call.get("values", [1.0, 0.0, 1.0, 0.0])
            values = {
                "temperature": raw_values[0],
                "top_k": raw_values[1],
                "top_p": raw_values[2],
                "min_p": raw_values[3],
            }
            if call.get("nonfinite", False):
                values["temperature"] = float("nan")
        elif defaults is None:
            values = {"temperature": 1.0, "top_k": 0, "top_p": 1.0, "min_p": 0.05}
        else:
            values = defaults
        C.cast(temperature, C.POINTER(C.c_float))[0] = values["temperature"]
        C.cast(top_k, C.POINTER(C.c_int))[0] = values["top_k"]
        C.cast(top_p, C.POINTER(C.c_float))[0] = values["top_p"]
        C.cast(min_p, C.POINTER(C.c_float))[0] = values["min_p"]


class ScenarioFakeSession(FakeSession):
    def __init__(self, engine: ScenarioFakeEngine, ctx: int) -> None:
        super().__init__(engine, ctx)
        self.scenario_native = engine.scenario_native

    @override
    def load_payload(self, file: BinaryIO, payload_bytes: int) -> None:
        if self.scenario_native.payload_load_error is not None:
            raise self.scenario_native.payload_load_error
        super().load_payload(file, payload_bytes)

    @override
    def sample(self, temperature: float, top_k: int, top_p: float, min_p: float, rng: C.c_uint64) -> int:
        result = super().sample(temperature, top_k, top_p, min_p, rng)
        self.scenario_native.operations.append("row" if self.scenario_native.verify_open else "anchor")
        return self.scenario_native.current_token if self.scenario_native.current_token < 0 else result

    @override
    def eval(self, token: int) -> None:
        self.scenario_native._eval(token)
        super().eval(token)


class ScenarioFakeEngine(FakeEngine):
    def __init__(self, native: ScenarioFakeNative) -> None:
        super().__init__(native)
        self.scenario_native = native

    @override
    def create_session(self, ctx: int) -> FakeSession:
        session = ScenarioFakeSession(self, ctx)
        self._sessions.add(session)
        self.scenario_native.sessions[session.raw] = session
        return session

    @override
    def is_stop(self, token: int) -> bool:
        return token in self.scenario_native.config.get("stop_tokens", set()) or super().is_stop(token)

    @override
    def is_stop_for_think_mode(self, token: int, mode: int) -> bool:
        return token in self.scenario_native.config.get("stop_tokens", set()) or super().is_stop_for_think_mode(
            token, mode
        )

    @override
    def tokenize(self, text: str, *, rendered: bool = False) -> list[int]:
        if rendered and text == "</think>":
            return self.scenario_native.config.get("end_think_tokens", [258])
        return super().tokenize(text, rendered=rendered)
