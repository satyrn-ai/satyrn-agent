"""The only Satyrn module that touches ctypes and raw native handles."""

from __future__ import annotations

import ctypes as C
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

from ds4py.errors import MissingBinding

from .bindings import DFLASH_BINDINGS, MTP_BINDINGS
from .errors import ConfigurationError, DFlashError, MTPError

_ERROR_BYTES = 256
_DFLASH_NAMES = tuple(binding.name for binding in DFLASH_BINDINGS)
_MTP_NAMES = tuple(binding.name for binding in MTP_BINDINGS)


class BindingSource(Protocol):
    def bind(self, name: str) -> Callable[..., Any]: ...


@dataclass(frozen=True, slots=True)
class NativeSampling:
    temperature: float
    top_k: int
    top_p: float
    min_p: float


@dataclass(frozen=True, slots=True)
class NativeMTPMetrics:
    committed_blocks: int
    drafts_offered: int
    drafts_accepted: int
    discarded_tails: int


class DFlashNative(Protocol):
    @property
    def missing_dflash(self) -> tuple[str, ...]: ...

    def has_dflash(self, engine_raw: int) -> bool: ...
    def verify_rows(self, engine_raw: int) -> int: ...
    def set_verify_mode(self, session_raw: int, mode: int) -> None: ...
    def draft(self, session_raw: int, anchor: int, maximum: int) -> list[int]: ...
    def verify(self, session_raw: int, anchor: int, drafts: Sequence[int]) -> None: ...
    def select(self, session_raw: int, row: int) -> None: ...
    def commit(self, session_raw: int, rows: int) -> None: ...
    def sampling_defaults(self, engine_raw: int) -> NativeSampling | None: ...


class MTPNative(Protocol):
    def mtp_configure(self, session_raw: int, mode: int, draft_tokens: int, p_min: float) -> None: ...
    def mtp_draft(self, session_raw: int, anchor: int, maximum: int) -> list[int]: ...
    def mtp_verify(self, session_raw: int, anchor: int, drafts: Sequence[int]) -> None: ...
    def mtp_select(self, session_raw: int, row: int) -> None: ...
    def mtp_commit(self, session_raw: int, rows: int) -> None: ...
    def mtp_metrics(self, session_raw: int) -> NativeMTPMetrics: ...


class DFlashPolicyNative(DFlashNative, Protocol):
    @property
    def verify_mode_available(self) -> bool: ...

    @property
    def missing_mtp(self) -> tuple[str, ...]: ...

    @property
    def mtp_bindings(self) -> tuple[str, ...]: ...

    def model_variant(self, engine_raw: int) -> int | None: ...
    def has_reasoning_effort(self, engine_raw: int) -> bool | None: ...
    def has_builtin_mtp(self, engine_raw: int) -> bool: ...
    def mtp_verify_rows(self, engine_raw: int) -> int: ...
    def mtp_configure(self, session_raw: int, mode: int, draft_tokens: int, p_min: float) -> None: ...
    def mtp_draft(self, session_raw: int, anchor: int, maximum: int) -> list[int]: ...
    def mtp_verify(self, session_raw: int, anchor: int, drafts: Sequence[int]) -> None: ...
    def mtp_select(self, session_raw: int, row: int) -> None: ...
    def mtp_commit(self, session_raw: int, rows: int) -> None: ...
    def mtp_metrics(self, session_raw: int) -> NativeMTPMetrics: ...


class CtypesDFlashNative:
    """Convert optional ds4 extension calls to checked Python values."""

    def __init__(self, native: BindingSource) -> None:
        self._native = native
        self._functions: dict[str, Callable[..., Any]] = {}

    def _bind(self, name: str) -> Callable[..., Any]:
        if name not in self._functions:
            self._functions[name] = self._native.bind(name)
        return self._functions[name]

    @property
    def verify_mode_available(self) -> bool:
        try:
            self._bind("ds4_session_set_verify_mode")
        except MissingBinding:
            return False
        return True

    @property
    def missing_dflash(self) -> tuple[str, ...]:
        return self._missing(_DFLASH_NAMES)

    @property
    def missing_mtp(self) -> tuple[str, ...]:
        return self._missing(_MTP_NAMES)

    @property
    def mtp_bindings(self) -> tuple[str, ...]:
        return _MTP_NAMES

    @property
    def missing_reasoning_effort(self) -> tuple[str, ...]:
        return self._missing(("ds4_engine_has_reasoning_effort",))

    def _missing(self, names: Sequence[str]) -> tuple[str, ...]:
        missing = []
        for name in names:
            try:
                self._bind(name)
            except MissingBinding:
                missing.append(name)
        return tuple(sorted(missing))

    def model_variant(self, engine_raw: int) -> int | None:
        try:
            function = self._bind("ds4_engine_model_variant")
        except MissingBinding:
            return None
        return int(function(engine_raw))

    def has_reasoning_effort(self, engine_raw: int) -> bool | None:
        try:
            function = self._bind("ds4_engine_has_reasoning_effort")
        except MissingBinding:
            return None
        return bool(function(engine_raw))

    def has_builtin_mtp(self, engine_raw: int) -> bool:
        return bool(self._bind("ds4_engine_has_builtin_mtp")(engine_raw))

    def mtp_verify_rows(self, engine_raw: int) -> int:
        rows = int(self._bind("ds4_engine_builtin_mtp_verify_rows")(engine_raw))
        if rows < 0:
            raise MTPError("ds4_engine_builtin_mtp_verify_rows", f"negative row count {rows}")
        return rows

    def device_compute_capability(self, engine_raw: int) -> int | None:
        try:
            function = self._bind("ds4_engine_device_compute_capability")
        except MissingBinding:
            return None
        value = int(function(engine_raw))
        return value if value >= 0 else None

    def set_prefill_rounded(self, engine_raw: int, *, rounded: bool | None) -> None:
        """Select Bonsai TensorOps prefill numerics, or reset to the native default.

        A None selection restores the environment default when the setter is
        present (mode -1) and tolerates an older library without the binding or
        a non-Metal backend, where no process-wide override exists.
        """
        name = "ds4_engine_set_bonsai25_mpp_rounded"
        try:
            function = self._bind(name)
        except MissingBinding as error:
            if rounded is None:
                return
            raise ConfigurationError(f"prefill_numerics requires {name}") from error
        mode = -1 if rounded is None else int(rounded)
        result = int(function(engine_raw, mode))
        if mode >= 0 and result != mode:
            raise ConfigurationError("prefill_numerics is supported only for Bonsai 2.5 on Metal")

    def mtp_configure(self, session_raw: int, mode: int, draft_tokens: int, p_min: float) -> None:
        error = C.create_string_buffer(_ERROR_BYTES)
        status = self._bind("ds4_session_builtin_mtp_configure")(
            session_raw,
            mode,
            draft_tokens,
            p_min,
            error,
            len(error),
        )
        _check_status("ds4_session_builtin_mtp_configure", status, error, MTPError)

    def mtp_draft(self, session_raw: int, anchor: int, maximum: int) -> list[int]:
        output = (C.c_int * max(maximum, 1))()
        error = C.create_string_buffer(_ERROR_BYTES)
        count = int(
            self._bind("ds4_session_builtin_mtp_draft")(
                session_raw,
                anchor,
                maximum,
                output,
                error,
                len(error),
            )
        )
        if count == -1:
            _raise_native("ds4_session_builtin_mtp_draft", error, MTPError)
        if not 0 <= count <= maximum:
            raise MTPError("ds4_session_builtin_mtp_draft", f"invalid draft count {count} for maximum {maximum}")
        return [int(token) for token in output[:count]]

    def mtp_verify(self, session_raw: int, anchor: int, drafts: Sequence[int]) -> None:
        values = tuple(drafts)
        draft_buffer = (C.c_int * max(len(values), 1))(*values)
        error = C.create_string_buffer(_ERROR_BYTES)
        status = self._bind("ds4_session_builtin_mtp_verify")(
            session_raw,
            anchor,
            draft_buffer,
            len(values),
            error,
            len(error),
        )
        _check_status("ds4_session_builtin_mtp_verify", status, error, MTPError)

    def mtp_select(self, session_raw: int, row: int) -> None:
        status = self._bind("ds4_session_builtin_mtp_verify_select")(session_raw, row)
        _check_status("ds4_session_builtin_mtp_verify_select", status, None, MTPError)

    def mtp_commit(self, session_raw: int, rows: int) -> None:
        error = C.create_string_buffer(_ERROR_BYTES)
        status = self._bind("ds4_session_builtin_mtp_verify_commit")(session_raw, rows, error, len(error))
        _check_status("ds4_session_builtin_mtp_verify_commit", status, error, MTPError)

    def mtp_metrics(self, session_raw: int) -> NativeMTPMetrics:
        committed = C.c_uint64()
        offered = C.c_uint64()
        accepted = C.c_uint64()
        discarded = C.c_uint64()
        status = self._bind("ds4_session_builtin_mtp_metrics")(
            session_raw,
            C.byref(committed),
            C.byref(offered),
            C.byref(accepted),
            C.byref(discarded),
        )
        _check_status("ds4_session_builtin_mtp_metrics", status, None, MTPError)
        return NativeMTPMetrics(
            int(committed.value),
            int(offered.value),
            int(accepted.value),
            int(discarded.value),
        )

    def has_dflash(self, engine_raw: int) -> bool:
        return bool(self._bind("ds4_engine_has_dflash")(engine_raw))

    def verify_rows(self, engine_raw: int) -> int:
        rows = int(self._bind("ds4_engine_verify_rows")(engine_raw))
        if rows < 0:
            raise DFlashError("ds4_engine_verify_rows", f"negative row count {rows}")
        return rows

    def set_verify_mode(self, session_raw: int, mode: int) -> None:
        status = self._bind("ds4_session_set_verify_mode")(session_raw, mode)
        _check_status("ds4_session_set_verify_mode", status)

    def draft(self, session_raw: int, anchor: int, maximum: int) -> list[int]:
        output = (C.c_int * max(maximum, 1))()
        error = C.create_string_buffer(_ERROR_BYTES)
        count = int(
            self._bind("ds4_session_dflash_draft")(
                session_raw,
                anchor,
                maximum,
                output,
                error,
                len(error),
            )
        )
        if count == -1:
            _raise_native("ds4_session_dflash_draft", error)
        if not 0 <= count <= maximum:
            raise DFlashError("ds4_session_dflash_draft", f"invalid draft count {count} for maximum {maximum}")
        return [int(token) for token in output[:count]]

    def verify(self, session_raw: int, anchor: int, drafts: Sequence[int]) -> None:
        values = tuple(drafts)
        draft_buffer = (C.c_int * max(len(values), 1))(*values)
        error = C.create_string_buffer(_ERROR_BYTES)
        status = self._bind("ds4_session_verify")(
            session_raw,
            anchor,
            draft_buffer,
            len(values),
            error,
            len(error),
        )
        _check_status("ds4_session_verify", status, error)

    def select(self, session_raw: int, row: int) -> None:
        status = self._bind("ds4_session_verify_select")(session_raw, row)
        _check_status("ds4_session_verify_select", status)

    def commit(self, session_raw: int, rows: int) -> None:
        error = C.create_string_buffer(_ERROR_BYTES)
        status = self._bind("ds4_session_verify_commit")(session_raw, rows, error, len(error))
        _check_status("ds4_session_verify_commit", status, error)

    def sampling_defaults(self, engine_raw: int) -> NativeSampling | None:
        try:
            function = self._bind("ds4_engine_sampling_defaults")
        except MissingBinding:
            return None
        temperature, top_p, min_p = C.c_float(), C.c_float(), C.c_float()
        top_k = C.c_int()
        function(engine_raw, C.byref(temperature), C.byref(top_k), C.byref(top_p), C.byref(min_p))
        values = (temperature.value, top_p.value, min_p.value)
        if (
            top_k.value < 0
            or not all(math.isfinite(value) for value in values)
            or temperature.value < 0
            or not 0 <= top_p.value <= 1
            or not 0 <= min_p.value <= 1
        ):
            raise DFlashError("ds4_engine_sampling_defaults", "invalid sampling defaults")
        return NativeSampling(float(temperature.value), int(top_k.value), float(top_p.value), float(min_p.value))


def _message(error: C.Array[C.c_char]) -> str:
    return bytes(error.value).decode("utf-8", "replace") or "native operation failed"


def _raise_native(
    operation: str,
    error: C.Array[C.c_char],
    error_type: type[DFlashError] = DFlashError,
) -> None:
    raise error_type(operation, _message(error))


def _check_status(
    operation: str,
    status: int,
    error: C.Array[C.c_char] | None = None,
    error_type: type[DFlashError] = DFlashError,
) -> None:
    if status == 0:
        return
    message = _message(error) if error is not None else f"native status {status}"
    raise error_type(operation, message)
