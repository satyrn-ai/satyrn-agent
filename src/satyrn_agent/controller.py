"""Satyrn runtime controls, session state, and footer ownership."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Never

from ds4py.engine.decode import PlainStep
from ds4py.engine.decode import SpeculativeStep as Ds4SpeculativeStep
from ds4py.tui_commands import CommandError
from pydantic_ai.messages import FunctionToolResultEvent

from .capabilities.think_budget import ThinkBudgetHook
from .config import DFlashMode, ModelFamily, MTPMode, ThinkBudgetConfig, ThinkCloseMode
from .dflash import DFlashStep, Recorder
from .errors import ConfigurationError, DFlashUnavailable
from .mtp import MTPRecorder, MTPStep, ResolvedMTPPolicy, resolve_mtp_policy

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from ds4py import Session
    from ds4py.engine.decode import DecodeStep
    from ds4py.engine.lifecycle import SessionEvent
    from ds4py.tui_commands import SlashCommandRegistry

    from ._native import DFlashPolicyNative
    from .config import SatyrnConfig

_STATE_KEY = "satyrn.runtime"
_DFLASH_USAGE = "/dflash [auto|on|off]"
_MTP_USAGE = "/mtp [auto|on|off]"
_THINK_USAGE = "/think-budget [<max_tokens> [bias]|off|close <bias|force>|until-first-write <on|off>]"
_MTP_OFF = ResolvedMTPPolicy(MTPMode.OFF, 0, None)
_MIN_MTP_VERIFY_ROWS = 2


@dataclass(slots=True)
class RuntimeState:
    requested: DFlashMode
    step: DecodeStep
    recorder: Recorder
    mtp_requested: MTPMode = MTPMode.AUTO
    mtp_policy: ResolvedMTPPolicy = field(default_factory=lambda: _MTP_OFF)
    mtp_recorder: MTPRecorder = field(default_factory=MTPRecorder)
    closed: bool = False

    def close(self) -> None:
        self.closed = True


def _verify_off(native: DFlashPolicyNative) -> int | None:
    return 0 if native.verify_mode_available else None


def _parse_think_budget(
    current: ThinkBudgetConfig | None,
    args: tuple[str, ...],
) -> ThinkBudgetConfig | None:
    match args:
        case ("off",):
            return None
        case ("close", mode):
            if current is None:
                raise CommandError(f"usage: {_THINK_USAGE}")
            try:
                close = ThinkCloseMode(mode)
            except ValueError as error:
                raise CommandError(f"usage: {_THINK_USAGE}") from error
            return replace(current, close=close)
        case ("until-first-write", enabled):
            if current is None or enabled not in {"on", "off"}:
                raise CommandError(f"usage: {_THINK_USAGE}")
            return replace(current, until_first_write=enabled == "on")
        case (("close" | "until-first-write"),):
            raise CommandError(f"usage: {_THINK_USAGE}")
        case _ if len(args) not in {1, 2}:
            raise CommandError(f"usage: {_THINK_USAGE}")
    try:
        maximum = int(args[0])
        bias = (current.bias if current is not None else 2.0) if len(args) == 1 else float(args[1])
        return ThinkBudgetConfig(maximum, bias) if current is None else replace(current, max_tokens=maximum, bias=bias)
    except (TypeError, ValueError) as error:
        raise CommandError(f"usage: {_THINK_USAGE}") from error


def select_step(  # noqa: PLR0913 - The policy needs native handles, configuration, and request context.
    native: DFlashPolicyNative,
    config: SatyrnConfig,
    engine_raw: int,
    backend: str,
    *,
    requested: DFlashMode | None = None,
    recorder: Recorder | None = None,
) -> tuple[DecodeStep, int | None]:
    """Resolve one between-prompt policy without mutating native state."""
    mode = config.dflash if requested is None else requested
    verify_off = _verify_off(native)

    if mode is DFlashMode.OFF or config.drafter_path is None:
        if mode is DFlashMode.ON:
            raise DFlashUnavailable("DFlash requires a drafter path")
        return PlainStep(), verify_off
    reason: str | None = None
    rows = 0
    if missing := native.missing_dflash:
        reason = f"DFlash bindings are missing: {', '.join(missing)}"
    elif backend != "metal":
        reason = f"DFlash requires Metal, not {backend}"
    elif not native.has_dflash(engine_raw):
        reason = "DFlash requires a loaded drafter"
    else:
        rows = native.verify_rows(engine_raw)
        if rows == 0:
            reason = "DFlash requires at least one verify row"
    if reason is not None:
        if mode is DFlashMode.ON:
            raise DFlashUnavailable(reason)
        return PlainStep(), verify_off
    step = DFlashStep(native, draft_tokens=config.draft_tokens, verify_rows=rows, recorder=recorder)
    return step, 1


def _acceptance(accepted: int, offered: int) -> str:
    if offered == 0:
        return "accept — (0/0)"
    return f"accept {100 * accepted / offered:.1f}% ({accepted}/{offered})"


class RuntimeController:
    """Own engine-lifetime policy; keep mutable mode and metrics in session state."""

    def __init__(  # noqa: PLR0913 - Controller composition mirrors the session/native boundary.
        self,
        session: Session,
        native: DFlashPolicyNative,
        config: SatyrnConfig,
        backend: str,
        model_family: ModelFamily,
        *,
        interactive: bool,
        end_think_token: int,
        closing_tokens: Sequence[int],
        vocab_size: int,
    ) -> None:
        self._session = session
        self._native = native
        self._config = config
        self._backend = backend
        self._family = model_family
        self._interactive = interactive
        self._closed = False
        self.think_hook = ThinkBudgetHook(config.think_budget, end_think_token, closing_tokens, vocab_size)
        self._live_state = session.state(
            _STATE_KEY, lambda: RuntimeState(config.dflash, PlainStep(), Recorder(), config.mtp)
        )
        self._resolved = False
        self._unsubscribes: list[Callable[[], None]] = [
            session.on_event(self._run_start, kinds={"run_start"}),
            session.on_event(self._agent_event, kinds={"agent_event"}),
        ]
        if interactive:
            self._unsubscribes.extend(
                [
                    session.on_event(self._session_start, kinds={"session_start"}),
                    session.on_event(self._run_end, kinds={"run_end"}),
                ]
            )

    @property
    def state(self) -> RuntimeState:
        self._live_state = self._session.state(
            _STATE_KEY,
            lambda: RuntimeState(self._config.dflash, PlainStep(), Recorder(), self._config.mtp),
        )
        return self._live_state

    @property
    def resolved_step(self) -> DecodeStep | None:
        """Return the last applied step without reopening a closed session."""
        return self._live_state.step if self._resolved else None

    def initialize(self) -> None:
        self._change(self._config.dflash, mtp_requested=self._config.mtp, publish=False)

    def _install(
        self,
        state: RuntimeState,
        step: DecodeStep,
        verify: int | None,
        policy: ResolvedMTPPolicy,
    ) -> None:
        # The initial idle guard proves decode setters succeed before mutation.
        # These synchronous calls have no generation or await boundary between them.
        self._live_state = state
        self._session.set_decode_step(step)
        self._resolved = True
        state.step = step
        state.mtp_policy = policy
        if verify is not None:
            self._session.on_worker(lambda handles: self._native.set_verify_mode(handles.session, verify)).result()

    def _install_plain(self, state: RuntimeState) -> None:
        state.step = PlainStep()
        self._install(state, state.step, _verify_off(self._native), _MTP_OFF)

    def _resolve_mtp(self, engine_raw: int, requested: MTPMode) -> ResolvedMTPPolicy:
        missing = set(self._native.missing_mtp)
        if missing and missing != set(self._native.mtp_bindings):
            raise ConfigurationError(f"built-in MTP bindings are ambiguous: {', '.join(sorted(missing))}")
        if missing:
            if requested is MTPMode.ON:
                raise ConfigurationError(f"built-in MTP bindings are missing: {', '.join(sorted(missing))}")
            has_head = False
        else:
            has_head = self._native.has_builtin_mtp(engine_raw)
        config = replace(self._config, mtp=requested)
        return resolve_mtp_policy(
            config,
            backend=self._backend,
            model_family=self._family,
            has_builtin_mtp=has_head,
        )

    def _configure_mtp(self, session_raw: int, policy: ResolvedMTPPolicy) -> None:
        # The native ABI documents OFF=0 and ON=2; policy resolution has already
        # converted AUTO to one of those concrete modes.
        mode = {MTPMode.OFF: 0, MTPMode.ON: 2}[policy.mode]
        p_min = policy.p_min if policy.p_min is not None else 0.0
        self._native.mtp_configure(session_raw, mode, policy.draft_tokens, p_min)

    def _select(
        self,
        engine_raw: int,
        session_raw: int,
        requested: DFlashMode,
        requested_mtp: MTPMode,
        state: RuntimeState,
    ) -> tuple[DecodeStep, int | None, ResolvedMTPPolicy]:
        if self._family is ModelFamily.QWEN4_35B and requested is DFlashMode.ON:
            raise DFlashUnavailable("Qwen4-35B does not support DFlash")
        if self._family is ModelFamily.BONSAI25:
            policy = self._resolve_mtp(engine_raw, requested_mtp)
            if requested is DFlashMode.ON:
                raise DFlashUnavailable("Bonsai does not support DFlash")
            if policy.mode is not MTPMode.ON:
                rows = 0
            else:
                rows = self._native.mtp_verify_rows(engine_raw)
                if rows < _MIN_MTP_VERIFY_ROWS:
                    raise ConfigurationError("built-in MTP requires at least two verify rows")
            if "ds4_session_builtin_mtp_configure" not in self._native.missing_mtp:
                self._configure_mtp(session_raw, policy)
            if policy.mode is not MTPMode.ON:
                return PlainStep(), _verify_off(self._native), policy
            step = MTPStep(
                self._native,
                draft_tokens=policy.draft_tokens,
                verify_rows=rows,
                recorder=state.mtp_recorder,
            )
            # Native MTP configure owns the shared verify mode.  Do not send
            # the DFlash OFF setter afterwards and disable the graph again.
            return step, None, policy
        policy = resolve_mtp_policy(
            replace(self._config, mtp=requested_mtp),
            backend=self._backend,
            model_family=self._family,
            has_builtin_mtp=False,
        )
        if self._family is ModelFamily.BONSAI2_9B:
            return self._select_bonsai2_9b(requested, policy)
        if self._family is ModelFamily.QWEN4_35B:
            engine = self._session.engine
            # Mirror ds4-py's default embedded-MTP gate at Satyrn's policy boundary.
            if engine.config.mtp and engine.info.has_speculative and engine.info.mtp_draft_tokens > 1:
                return Ds4SpeculativeStep(), _verify_off(self._native), policy
            return PlainStep(), _verify_off(self._native), policy
        if self._family is not ModelFamily.QWEN35:
            raise ConfigurationError(f"unsupported model family {self._family}")
        step, verify = select_step(
            self._native,
            self._config,
            engine_raw,
            self._backend,
            requested=requested,
            recorder=state.recorder,
        )
        return step, verify, policy

    def _select_bonsai2_9b(
        self, requested: DFlashMode, policy: ResolvedMTPPolicy
    ) -> tuple[DecodeStep, int | None, ResolvedMTPPolicy]:
        if requested is DFlashMode.ON:
            raise DFlashUnavailable("Bonsai 2 9B does not support DFlash")
        return PlainStep(), _verify_off(self._native), policy

    def _change(
        self,
        requested: DFlashMode,
        *,
        mtp_requested: MTPMode | None = None,
        publish: bool,
    ) -> None:
        state = self.state
        requested_mtp = state.mtp_requested if mtp_requested is None else mtp_requested
        previous_policy = state.mtp_policy
        # This no-op replacement is the public idle/paused-round guard. No
        # native reconfiguration happens until it succeeds.
        self._session.set_decode_step(state.step)
        step, verify, policy = self._session.on_worker(
            lambda handles: self._select(
                handles.engine,
                handles.session,
                requested,
                requested_mtp,
                state,
            )
        ).result()
        try:
            self._install(state, step, verify, policy)
        except BaseException as error:  # noqa: BLE001 - Roll back before propagating native or cancellation failures.
            self._fail_change(state, requested, requested_mtp, previous_policy, error)
        state.requested = requested
        state.mtp_requested = requested_mtp
        if publish:
            self.publish_status()

    def _restore_mtp(self, previous: ResolvedMTPPolicy) -> None:
        if self._family is not ModelFamily.BONSAI25:
            return
        if "ds4_session_builtin_mtp_configure" in self._native.missing_mtp:
            return
        self._session.on_worker(lambda handles: self._configure_mtp(handles.session, previous)).result()

    def _fail_change(
        self,
        state: RuntimeState,
        requested: DFlashMode,
        requested_mtp: MTPMode,
        previous_policy: ResolvedMTPPolicy,
        error: BaseException,
    ) -> Never:
        state.requested = requested
        state.mtp_requested = requested_mtp
        cleanup_error: BaseException | None = None
        try:
            self._install_plain(state)
            # Record the intended rollback before attempting it. A native
            # restore failure is reported below and can leave native state divergent.
            state.mtp_policy = previous_policy
            self._restore_mtp(previous_policy)
        except BaseException as cleanup:  # noqa: BLE001 - Preserve the native failure and best-effort cleanup failure.
            cleanup_error = cleanup
        self.publish_status(resolved="off", error=cleanup_error is not None)
        if cleanup_error is not None:
            raise error from cleanup_error
        raise error

    def before_identity_change(self) -> None:
        self._install_plain(self.state)

    def after_identity_change(self) -> None:
        self._change(self._config.dflash, mtp_requested=self._config.mtp, publish=True)

    def _run_start(self, event: SessionEvent) -> None:
        self.think_hook.start_run()

    def _agent_event(self, event: SessionEvent) -> None:
        inner = event.payload.get("event")
        if not isinstance(inner, FunctionToolResultEvent):
            return
        part = inner.part
        if part.outcome == "success" and part.tool_name in {"write_file", "edit_file", "write", "edit"}:
            self.think_hook.suppress_thinking()

    def _session_start(self, event: SessionEvent) -> None:
        self.think_hook.set(self._config.think_budget)
        self.publish_status(resolved="off", mtp_resolved="off")

    def _run_end(self, event: SessionEvent) -> None:
        self.publish_status()

    def status_text(self, *, resolved: str | None = None, error: bool = False) -> str:
        state = self.state
        requested = state.requested.value
        actual = ("on" if isinstance(state.step, DFlashStep) else "off") if resolved is None else resolved
        mode = "error" if error else requested if requested == actual else f"{requested}/{actual}"
        metrics = state.recorder.snapshot()
        acceptance = _acceptance(metrics.drafts_accepted, metrics.drafts_offered)
        return f"dflash: {mode}, {acceptance}"

    def mtp_status_text(self, *, resolved: str | None = None, error: bool = False) -> str:
        state = self.state
        requested = state.mtp_requested.value
        actual = ("on" if isinstance(state.step, MTPStep) else "off") if resolved is None else resolved
        mode = "error" if error else requested if requested == actual else f"{requested}/{actual}"
        metrics = state.mtp_recorder.snapshot()
        acceptance = _acceptance(metrics.drafts_accepted, metrics.drafts_offered)
        return f"mtp: {mode}, {acceptance}"

    @property
    def mtp_visible(self) -> bool:
        """Whether the current model and requested policy expose MTP status."""
        return self._mtp_visible(self.state)

    def _mtp_visible(self, state: RuntimeState) -> bool:
        if self._family is ModelFamily.BONSAI2_9B:
            return False
        return (
            self._family is ModelFamily.BONSAI25
            or state.mtp_requested is not MTPMode.AUTO
            or isinstance(state.step, MTPStep)
        )

    def publish_status(
        self,
        *,
        resolved: str | None = None,
        mtp_resolved: str | None = None,
        error: bool = False,
    ) -> None:
        if self._interactive:
            self._session.emit("status", key="dflash", text=self.status_text(resolved=resolved, error=error))
            if self._mtp_visible(self.state):
                self._session.emit(
                    "status",
                    key="mtp",
                    text=self.mtp_status_text(resolved=mtp_resolved, error=error),
                )

    def set_dflash(self, *args: str) -> str:
        if len(args) > 1 or (args and args[0] not in {mode.value for mode in DFlashMode}):
            raise CommandError(f"usage: {_DFLASH_USAGE}")
        if not args:
            return self.status_text()
        self._change(DFlashMode(args[0]), publish=True)
        return self.status_text()

    def set_mtp(self, *args: str) -> str:
        if len(args) > 1 or (args and args[0] not in {mode.value for mode in MTPMode}):
            raise CommandError(f"usage: {_MTP_USAGE}")
        if not args:
            return self.mtp_status_text()
        self._change(self.state.requested, mtp_requested=MTPMode(args[0]), publish=True)
        return self.mtp_status_text()

    def _think_text(self) -> str:
        setting = self.think_hook.snapshot()
        if setting is None:
            return "think budget off"
        first_write = "on" if setting.until_first_write else "off"
        return (
            f"think budget {setting.max_tokens} tokens, bias {setting.bias}, "
            f"close {setting.close}, until first write {first_write}"
        )

    def set_think_budget(self, *args: str) -> str:
        if not args:
            return self._think_text()
        setting = _parse_think_budget(self.think_hook.snapshot(), args)
        self._session.set_decode_step(self.state.step)
        self.think_hook.set(setting)
        return self._think_text()

    def configure_commands(self, registry: SlashCommandRegistry) -> None:
        registry.register("dflash", self.set_dflash, description="Set DFlash mode", usage=_DFLASH_USAGE)
        registry.register("mtp", self.set_mtp, description="Set built-in MTP mode", usage=_MTP_USAGE)
        registry.register(
            "think-budget",
            self.set_think_budget,
            description="Set the soft think budget",
            usage=_THINK_USAGE,
        )
        self.publish_status()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.think_hook.set(None)
        for unsubscribe in self._unsubscribes:
            unsubscribe()
        self._unsubscribes.clear()
