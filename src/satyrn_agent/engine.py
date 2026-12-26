"""Open and configure one downstream ds4-py engine/session pair."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Self

import ds4py
from ds4py import EngineError, ThinkMode

from ._native import CtypesDFlashNative
from .capabilities.sampling import FamilySamplingProfile, bonsai2_9b_sampling_profile, merge_sampling
from .capabilities.think_budget import THINKING_BUDGET_CLOSE, resolve_end_think
from .config import ModelFamily, PrefillNumerics, SatyrnConfig
from .controller import RuntimeController
from .dflash import DFlashMetrics, DFlashStep
from .mtp import MTPMetrics, MTPStep, resolve_think_mode, validate_bonsai_sampling

if TYPE_CHECKING:
    import threading
    from pathlib import Path

    from ds4py import Engine, Session
    from ds4py._native.protocol import Native
    from ds4py.agent_composition import EngineOpenOptions
    from ds4py.engine.decode import DecodeStep
    from ds4py.engine.sampling import SamplingPolicy

    from ._native import NativeMTPMetrics


class SatyrnEngine:
    """Thin engine-factory wrapper; the configured session is ds4-py's own."""

    def __init__(  # noqa: PLR0913 - Wrapper construction mirrors native-open options.
        self,
        engine: Engine,
        config: SatyrnConfig,
        seed: int | None,
        *,
        think: int,
        interactive: bool = False,
        embedded_mtp: bool = False,
    ) -> None:
        self._engine = engine
        self._config = config
        self._seed = seed
        self._think = think
        self._interactive = interactive
        self._embedded_mtp = embedded_mtp
        self._presence_penalty: float | None = None
        self._family: ModelFamily | None = None
        self._session: Session | None = None
        self._native = CtypesDFlashNative(engine.native)
        self._finished_step: DecodeStep | None = None
        self._controller: RuntimeController | None = None
        self._closed = False

    def configure_sampling(self, options: EngineOpenOptions) -> SamplingPolicy:
        """Apply generic CLI sampling through ds4-py's override owner."""
        self._presence_penalty = options.presence_penalty
        return self._engine.configure_sampling(
            temperature=options.temperature,
            top_k=options.top_k,
            top_p=options.top_p,
            min_p=options.min_p,
            presence_penalty=options.presence_penalty,
            seed=options.seed,
        )

    def session(self) -> Session:
        if self._closed:
            raise EngineError("engine is closed")
        if self._session is not None:
            raise EngineError("one session per engine")
        session = self._engine.session()
        self._session = session
        try:
            native = self._native
            info = self._engine.info
            model_family = self._model_family(session, native)
            self._family = model_family
            # Process-wide native state; apply or reset it before the first prefill.
            numerics = self._config.prefill_numerics
            rounded = None if numerics is None else numerics is PrefillNumerics.ROUNDED
            session.on_worker(lambda handles: native.set_prefill_rounded(handles.engine, rounded=rounded)).result()
            supports_effort = session.on_worker(lambda handles: native.has_reasoning_effort(handles.engine)).result()
            think = resolve_think_mode(
                self._config,
                think=self._think,
                supports_effort=supports_effort,
                model_family=model_family,
            )
            validate_bonsai_sampling(
                model_family=model_family,
                think=think,
                sampling=self._config.sampling,
            )
            sampling_profile = self._sampling_profile(think, model_family)
            self._controller = RuntimeController(
                session,
                native,
                self._config,
                self._engine.native.backend,
                model_family,
                interactive=self._interactive,
                end_think_token=resolve_end_think(self._engine),
                closing_tokens=self._engine.tokenize(THINKING_BUDGET_CLOSE, rendered=True),
                vocab_size=info.vocab_size,
            )
            session.add_logits_hook(self._controller.think_hook)
            self._engine.configure_sampling(
                temperature=self._config.sampling.temperature,
                top_k=self._config.sampling.top_k,
                top_p=self._config.sampling.top_p,
                min_p=self._config.sampling.min_p,
                presence_penalty=self._presence_penalty,
                seed=self._seed,
            )
            session.set_think(think)
            defaults = (
                None
                if model_family is ModelFamily.QWEN4_35B
                else session.on_worker(lambda handles: native.sampling_defaults(handles.engine)).result()
            )
            self._engine.sampling_defaults = merge_sampling(
                self._engine.sampling_defaults,
                defaults,
                self._config.sampling,
                self._seed,
                profile=sampling_profile,
            )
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
        variant = session.on_worker(lambda handles: native.model_variant(handles.engine)).result()
        if variant is None:
            # The optional variant binding is absent. A common-only Qwen4
            # library still identifies itself through ds4-py's EngineInfo;
            # preserve Qwen4 sampling and MTP policy without the binding.
            if session.engine.info.is_qwen4_35b:
                return ModelFamily.QWEN4_35B
            # An older library predates the variant identity and can only be the
            # Qwen series; Bonsai requires the Stage 0 fingerprint.
            return ModelFamily.QWEN35
        return ModelFamily.from_variant(variant)

    @property
    def backend(self) -> str:
        return self._engine.native.backend

    @property
    def model_name(self) -> str:
        return self._engine.config.model.name

    @property
    def controller(self) -> RuntimeController:
        if self._controller is None:
            raise EngineError("session is not configured")
        return self._controller

    @property
    def decode_step(self) -> DecodeStep | None:
        return self._finished_step if self._closed or self._controller is None else self._controller.state.step

    def _sampling_profile(self, think: int, family: ModelFamily | None) -> FamilySamplingProfile | None:
        if family is not ModelFamily.BONSAI2_9B:
            return None
        profile = bonsai2_9b_sampling_profile(think)
        if self._presence_penalty is not None:
            profile = replace(profile, presence_penalty=self._presence_penalty)
        return profile

    @property
    def sampling_defaults(self) -> SamplingPolicy:
        base = self._engine.sampling_defaults
        profile = self._sampling_profile(self._engine.think, self._family)
        if profile is None:
            return base
        return merge_sampling(
            base,
            None,
            self._config.sampling,
            self._seed,
            profile=profile,
        )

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
        session = self._session
        if session is None:
            raise EngineError("native MTP metrics require an initialized session")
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
    embedded_mtp: bool = False,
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
        mtp=embedded_mtp,
    )
    return SatyrnEngine(
        engine,
        resolved,
        seed,
        think=think,
        interactive=interactive,
        embedded_mtp=embedded_mtp,
    )
