"""Open and configure one downstream ds4-py engine/session pair."""

from __future__ import annotations

from typing import TYPE_CHECKING, Self, cast

import ds4py
from ds4py import EngineError, ThinkMode

from ._native import CtypesDFlashNative
from .capabilities.sampling import merge_sampling
from .capabilities.think_budget import THINKING_BUDGET_CLOSE, resolve_end_think
from .config import ModelFamily, SatyrnConfig
from .controller import RuntimeController
from .dflash import DFlashMetrics, DFlashStep
from .mtp import MTPMetrics, MTPStep, resolve_think_mode, validate_bonsai_sampling

if TYPE_CHECKING:
    import threading
    from pathlib import Path

    from ds4py import Engine, Session
    from ds4py._native.protocol import Native
    from ds4py.engine.decode import DecodeStep
    from ds4py.engine.sampling import SamplingPolicy

    from ._native import NativeMTPMetrics


class SatyrnEngine:
    """Thin engine-factory wrapper; the configured session is ds4-py's own."""

    def __init__(
        self,
        engine: Engine,
        config: SatyrnConfig,
        seed: int | None,
        *,
        think: int,
        interactive: bool = False,
    ) -> None:
        self._engine = engine
        self._config = config
        self._seed = seed
        self._think = think
        self._interactive = interactive
        self._session: Session | None = None
        self._native = CtypesDFlashNative(engine.native)
        self._finished_step: DecodeStep | None = None
        self._controller: RuntimeController | None = None
        self._closed = False

    def session(self) -> Session:
        if self._closed:
            raise EngineError("engine is closed")
        if self._session is not None:
            raise EngineError("one session per engine")
        session = self._engine.session()
        self._session = session
        try:
            native = self._native
            model_family = self._model_family(session, native)
            defaults = session.on_worker(lambda handles: native.sampling_defaults(handles.engine)).result()
            self._engine.sampling_defaults = merge_sampling(
                self._engine.sampling_defaults,
                defaults,
                self._config.sampling,
                self._seed,
                family=model_family,
            )
            supports_effort = session.on_worker(lambda handles: native.has_reasoning_effort(handles.engine)).result()
            if model_family is ModelFamily.MELLUM:
                # Mellum's template has no reasoning_effort instruction.
                supports_effort = False
            think = resolve_think_mode(self._config, think=self._think, supports_effort=supports_effort)
            validate_bonsai_sampling(
                model_family=model_family,
                think=think,
                sampling=self._config.sampling,
            )
            self._controller = RuntimeController(
                session,
                native,
                self._config,
                self._engine.native.backend,
                model_family,
                interactive=self._interactive,
                end_think_token=resolve_end_think(self._engine),
                closing_tokens=self._engine.tokenize(THINKING_BUDGET_CLOSE, rendered=True),
                vocab_size=self._engine.info.vocab_size,
            )
            session.add_logits_hook(self._controller.think_hook)
            session.set_think(think)
            self._controller.initialize()
        except BaseException as error:
            try:
                self.close()
            except BaseException as close_error:  # noqa: BLE001 - Preserve the original setup failure.
                error.add_note(
                    f"Satyrn engine close failed after session setup error: {type(close_error).__name__}: {close_error}"
                )
            raise
        return session

    @staticmethod
    def _model_family(session: Session, native: CtypesDFlashNative) -> ModelFamily:
        if session.engine.info.is_mellum:
            # The positive predicate wins over an older variant table; Bonsai
            # still requires the variant fingerprint from its library.
            return ModelFamily.MELLUM
        variant = session.on_worker(lambda handles: native.model_variant(handles.engine)).result()
        if variant is None:
            # Libraries without the variant API use Qwen controls unless the
            # Mellum predicate identified the model above.
            return ModelFamily.QWEN35
        return ModelFamily.from_variant(variant)

    @property
    def controller(self) -> RuntimeController:
        if self._controller is None:
            raise EngineError("session is not configured")
        return self._controller

    @property
    def decode_step(self) -> DecodeStep | None:
        return self._finished_step if self._closed or self._controller is None else self._controller.state.step

    @property
    def sampling_defaults(self) -> SamplingPolicy:
        return self._engine.sampling_defaults

    @property
    def device_compute_capability(self) -> int | None:
        """The opened CUDA device's capability as major * 10 + minor, if known."""
        if self._closed or self._session is None:
            return None
        session = self._session
        return session.on_worker(lambda handles: self._native.device_compute_capability(handles.engine)).result()

    @property
    def dflash_metrics(self) -> DFlashMetrics | None:
        step = self.decode_step
        if isinstance(step, DFlashStep):
            return step.metrics
        return None

    @property
    def mtp_metrics(self) -> MTPMetrics | None:
        step = self.decode_step
        if isinstance(step, MTPStep):
            return step.metrics
        return None

    @property
    def mtp_native_metrics(self) -> NativeMTPMetrics | None:
        """Read the optional native MTP counters separately from host metrics."""
        if self._closed or not isinstance(self.decode_step, MTPStep):
            return None
        session = cast("Session", self._session)
        return session.on_worker(lambda handles: self._native.mtp_metrics(handles.session)).result()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            if self._controller is not None:
                self._finished_step = self._controller.resolved_step
                self._controller.close()
            self._engine.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def open(  # noqa: PLR0913 - Mirror ds4-py's native-open options without hiding their contracts.
    model: str | Path = "ds4flash.gguf",
    *,
    config: SatyrnConfig | None = None,
    ctx: int = 100_000,
    backend: str | None = None,
    think: int = ThinkMode.HIGH,
    seed: int | None = None,
    threads: int = 0,
    lib: str | Path | None = None,
    native: Native | None = None,
    cancel: threading.Event | None = None,
    interactive: bool = False,
    ssd_streaming: bool = False,
    ssd_streaming_cache_bytes: int | None = None,
) -> SatyrnEngine:
    """Open ds4-py with Satyrn's explicit drafter and decode configuration."""
    resolved = SatyrnConfig() if config is None else config
    engine = ds4py.open(
        model,
        ctx=ctx,
        backend=backend,
        think=think,
        seed=seed,
        threads=threads,
        mtp_path=resolved.drafter_path,
        mtp_draft_tokens=resolved.draft_tokens,
        lib=lib,
        native=native,
        cancel=cancel,
        ssd_streaming=ssd_streaming,
        ssd_streaming_cache_bytes=ssd_streaming_cache_bytes,
    )
    return SatyrnEngine(engine, resolved, seed, think=think, interactive=interactive)
