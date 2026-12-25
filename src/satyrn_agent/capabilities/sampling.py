"""Merge family, native, and explicit sampling defaults before generation."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from ds4py import ThinkMode

if TYPE_CHECKING:
    from ds4py.engine.sampling import SamplingPolicy

    from satyrn_agent._native import NativeSampling
    from satyrn_agent.config import SamplingOverrides


@dataclass(frozen=True, slots=True)
class FamilySamplingProfile:
    """Model-card defaults for a family and resolved think mode."""

    temperature: float
    top_k: int
    top_p: float
    min_p: float
    presence_penalty: float


def bonsai2_9b_sampling_profile(think: int) -> FamilySamplingProfile:
    """Return the documented Bonsai 2 9B thinking or non-thinking profile."""
    if int(think) == int(ThinkMode.NONE):
        return FamilySamplingProfile(0.7, 20, 0.8, 0.0, 1.5)
    return FamilySamplingProfile(1.0, 20, 0.95, 0.0, 1.0)


def merge_sampling(
    base: SamplingPolicy,
    native: NativeSampling | None,
    overrides: SamplingOverrides,
    seed: int | None,
    *,
    profile: FamilySamplingProfile | None = None,
) -> SamplingPolicy:
    """Return defaults without treating an explicit zero as missing."""
    merged = base
    if native is not None:
        merged = replace(
            merged,
            temperature=native.temperature,
            top_k=native.top_k,
            top_p=native.top_p,
            min_p=native.min_p,
        )
    if profile is not None:
        merged = replace(
            merged,
            temperature=profile.temperature,
            top_k=profile.top_k,
            top_p=profile.top_p,
            min_p=profile.min_p,
            presence_penalty=profile.presence_penalty,
        )
    return replace(
        merged,
        temperature=merged.temperature if overrides.temperature is None else overrides.temperature,
        top_k=merged.top_k if overrides.top_k is None else overrides.top_k,
        top_p=merged.top_p if overrides.top_p is None else overrides.top_p,
        min_p=merged.min_p if overrides.min_p is None else overrides.min_p,
        seed=merged.seed if seed is None else seed,
    )
