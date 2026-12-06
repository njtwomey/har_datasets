"""Resampling and filtering steps: ``Resample``, ``Bandpass``, ``Lowpass``, ``Highpass``, ``Detrend``."""

from __future__ import annotations

from typing import Literal, Self

from pydantic import Field, model_validator

from har_datasets.core.dataset import HARDataset
from har_datasets.flows.steps.base import INTO, Step, ValueStep, below_nyquist, register_step
from har_datasets.transforms import filters
from har_datasets.transforms.resample import resample


@register_step
class Resample(Step):
    """Resample to ``fs`` Hz (see :func:`~har_datasets.transforms.resample.resample`).

    Channels: unchanged.
    """

    kind: Literal["resample"] = "resample"
    fs: float = Field(gt=0)

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        return resample(ds, self.fs)


@register_step
class Bandpass(ValueStep):
    """Butterworth filter; ``low``/``high`` in Hz (one may be omitted: a high-pass or a low-pass).

    Channels: unchanged, filtered in place; with ``into``, the filtered copies are added.
    ``Bandpass(low=0.5, high=3, modalities=["acc"], into="acc_band")``: ``wrist.acc.x`` -> ``wrist.acc.x``,
    ``wrist.acc_band.x``.
    """

    kind: Literal["bandpass"] = "bandpass"
    low: float | None = Field(None, gt=0, description="Lower cut-off in Hz (None: a low-pass)")
    high: float | None = Field(None, gt=0, description="Upper cut-off in Hz (None: a high-pass)")
    order: int = Field(4, ge=1)
    modalities: list[str] | None = None
    into: str | None = Field(None, description=INTO)

    @model_validator(mode="after")
    def _band(self) -> Self:
        """A band needs a cut-off, and ``low < high``."""
        if self.low is None and self.high is None:
            raise ValueError("Bandpass needs low, high or both")
        if self.low is not None and self.high is not None and self.low >= self.high:
            raise ValueError(f"Bandpass needs low < high, got low={self.low}, high={self.high}")
        return self

    def check(self, ds: HARDataset) -> None:
        """Cut-offs must be below the Nyquist frequency."""
        below_nyquist(self, ds, low=self.low, high=self.high)

    def values(self, ds: HARDataset, modalities: list[str] | None) -> HARDataset:
        """Filter the channels of ``modalities``."""
        if self.low is not None and self.high is not None:
            return filters.filter_signal(ds, (self.low, self.high), "bandpass", self.order, modalities)
        if self.high is not None:
            return filters.filter_signal(ds, self.high, "low", self.order, modalities)
        assert self.low is not None  # checked when the step was made
        return filters.filter_signal(ds, self.low, "high", self.order, modalities)


@register_step
class Lowpass(ValueStep):
    """Zero-phase Butterworth low-pass (noise removal).

    Channels: unchanged, filtered in place; with ``into``, the filtered copies are added.
    ``Lowpass(cutoff=1, modalities=["acc"], into="acc_lp")``: ``wrist.acc.x`` -> ``wrist.acc.x``, ``wrist.acc_lp.x``.
    """

    kind: Literal["lowpass"] = "lowpass"
    cutoff: float = Field(gt=0, description="Cutoff in Hz")
    order: int = Field(4, ge=1)
    modalities: list[str] | None = None
    into: str | None = Field(None, description=INTO)

    def check(self, ds: HARDataset) -> None:
        """The cut-off must be below the Nyquist frequency."""
        below_nyquist(self, ds, cutoff=self.cutoff)

    def values(self, ds: HARDataset, modalities: list[str] | None) -> HARDataset:
        """Filter the channels of ``modalities``."""
        return filters.filter_signal(ds, self.cutoff, "low", self.order, modalities)


@register_step
class Highpass(ValueStep):
    """Zero-phase Butterworth high-pass (drift / gravity removal).

    Channels: unchanged, filtered in place, so a high-passed accelerometer is still ``acc``; with ``into``, the
    filtered copies are added. ``Highpass(cutoff=0.3, modalities=["acc"], into="acc_hp")``: ``wrist.acc.x`` ->
    ``wrist.acc.x``, ``wrist.acc_hp.x``.
    """

    kind: Literal["highpass"] = "highpass"
    cutoff: float = Field(gt=0, description="Cutoff in Hz")
    order: int = Field(4, ge=1)
    modalities: list[str] | None = None
    into: str | None = Field(None, description=INTO)

    def check(self, ds: HARDataset) -> None:
        """The cut-off must be below the Nyquist frequency."""
        below_nyquist(self, ds, cutoff=self.cutoff)

    def values(self, ds: HARDataset, modalities: list[str] | None) -> HARDataset:
        """Filter the channels of ``modalities``."""
        return filters.filter_signal(ds, self.cutoff, "high", self.order, modalities)


@register_step
class Detrend(ValueStep):
    """Remove each session's mean (``constant``) or linear trend (``linear``) per channel.

    Channels: unchanged, detrended in place; with ``into``, the detrended copies are added.
    """

    kind: Literal["detrend"] = "detrend"
    type: Literal["constant", "linear"] = "linear"
    modalities: list[str] | None = None
    into: str | None = Field(None, description=INTO)

    def values(self, ds: HARDataset, modalities: list[str] | None) -> HARDataset:
        """Detrend the channels of ``modalities``."""
        return filters.detrend(ds, self.type, modalities)
