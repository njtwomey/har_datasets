"""Cleaning steps: ``Interpolate`` (gaps), ``Clip`` (sensor ranges), ``MedianFilter`` (spikes)."""

from __future__ import annotations

from typing import Literal, Self

from pydantic import Field, model_validator

from har_datasets.core.dataset import HARDataset
from har_datasets.flows.steps.base import INTO, Step, ValueStep, register_step
from har_datasets.transforms import cleaning, filters


@register_step
class Interpolate(Step):
    """Fill non-finite gaps up to ``max_gap`` seconds; split sessions at longer gaps.

    Channels: unchanged.
    """

    kind: Literal["interpolate"] = "interpolate"
    max_gap: float = Field(1.0, ge=0)

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        return cleaning.interpolate_missing(ds, self.max_gap)


@register_step
class Clip(ValueStep):
    """Clip values, e.g. to a common sensor range (``low=-78.5, high=78.5`` for ±8 g).

    Channels: unchanged, clipped in place; with ``into``, the clipped copies are added.
    """

    kind: Literal["clip"] = "clip"
    low: float | None = None
    high: float | None = None
    modalities: list[str] | None = None
    into: str | None = Field(None, description=INTO)

    @model_validator(mode="after")
    def _range(self) -> Self:
        """``low <= high`` when both are given."""
        if self.low is not None and self.high is not None and self.low > self.high:
            raise ValueError(f"Clip needs low <= high, got low={self.low}, high={self.high}")
        return self

    def values(self, ds: HARDataset, modalities: list[str] | None) -> HARDataset:
        """Clip the channels of ``modalities``."""
        return cleaning.clip(ds, self.low, self.high, modalities)


@register_step
class MedianFilter(ValueStep):
    """Running median over ``kernel`` seconds (spike removal).

    Channels: unchanged, filtered in place; with ``into`` (e.g. ``"{modality}_med"``), the filtered copies are added.
    """

    kind: Literal["median_filter"] = "median_filter"
    kernel: float = Field(0.1, gt=0)
    modalities: list[str] | None = None
    into: str | None = Field(None, description=INTO)

    def values(self, ds: HARDataset, modalities: list[str] | None) -> HARDataset:
        """Filter the channels of ``modalities``."""
        return filters.median_filter(ds, self.kernel, modalities)
