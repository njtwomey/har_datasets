"""Steps that add derived signals: gravity and body motion, magnitudes, jerk, gravity-aligned axes, tilt."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import Field, field_validator

from har_datasets.core.dataset import HARDataset
from har_datasets.flows.steps.base import Step, below_nyquist, check_modalities, register_step
from har_datasets.transforms import derived, filters, orientation


@register_step
class SeparateGravity(Step):
    """Split accelerometers into body and gravity components (see :func:`~har_datasets.transforms.separate_gravity`).

    Channels: each ``acc`` channel is replaced by two, named by ``body`` and ``gravity``: ``wrist.acc.x`` ->
    ``wrist.acc_body.x``, ``wrist.acc_grav.x``.
    """

    OMIT_DEFAULT = ("body", "gravity")
    kind: Literal["separate_gravity"] = "separate_gravity"
    cutoff: float = Field(0.3, gt=0, description="Cut-off (Hz) between gravity and body motion")
    order: int = Field(3, ge=1)
    body: str = Field("acc_body", description="Modality of the body component (high-passed)")
    gravity: str = Field("acc_grav", description="Modality of the gravity component (low-passed)")

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        below_nyquist(self, ds, cutoff=self.cutoff)
        return filters.separate_gravity(ds, self.cutoff, self.order, body=self.body, gravity=self.gravity)


@register_step
class AddMagnitude(Step):
    """Append vector-norm channels for tri-axial sensors (``order`` 2 = Euclidean, 1, or ``"inf"``).

    Channels: adds one axis per x/y/z sensor of ``modalities``: ``wrist.acc.{x,y,z}`` -> + ``wrist.acc.norm``
    (``norm1`` for order 1, ``norminf`` for ``"inf"``).
    """

    SET_LIKE = ("modalities",)
    kind: Literal["add_magnitude"] = "add_magnitude"
    modalities: list[str] = Field(["acc", "gyro"], description="Modalities whose x/y/z sensors get a norm")
    order: float | Literal["inf"] = Field(2.0, description='Norm order: 2 (Euclidean), 1, ... or "inf"')

    @field_validator("order")
    @classmethod
    def _order(cls, value: float | str) -> float | str:
        """Positive orders only; an infinite one is written ``"inf"`` (so both spellings are the same step)."""
        if value in ("inf", math.inf):
            return "inf"
        if not (isinstance(value, float | int) and value > 0):
            raise ValueError(f'The norm order must be positive or "inf", got {value!r}')
        return float(value)

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        if not check_modalities(self, ds, self.modalities):
            return ds
        return derived.add_magnitude(ds, self.modalities, order=self.order)


@register_step
class AddJerk(Step):
    """Append first-difference (jerk) channels for the given modalities.

    Channels: adds ``d<axis>`` for every channel of ``modalities``, in ``<unit>/s``: ``wrist.acc.x`` -> +
    ``wrist.acc.dx``. Order matters: after ``AddMagnitude``, ``wrist.acc.norm`` also gets ``wrist.acc.dnorm``.
    """

    SET_LIKE = ("modalities",)
    kind: Literal["add_jerk"] = "add_jerk"
    modalities: list[str] = Field(["acc"], description="Modalities whose channels get their first difference")

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        if not check_modalities(self, ds, self.modalities):
            return ds
        return derived.add_jerk(ds, self.modalities)


@register_step
class VerticalHorizontal(Step):
    """Add gravity-aligned ``vertical`` / ``horizontal`` acceleration (orientation invariant about gravity).

    Channels: adds two axes per x/y/z sensor: ``wrist.acc.{x,y,z}`` -> + ``wrist.acc.vertical``,
    ``wrist.acc.horizontal``. With ``keep=False`` the x/y/z channels are dropped.
    """

    SET_LIKE = ("modalities",)
    kind: Literal["vertical_horizontal"] = "vertical_horizontal"
    modalities: list[str] = Field(["acc"], description="Accelerometer modalities to split along gravity")
    cutoff: float = Field(0.3, gt=0, description="Cut-off (Hz) of the low-pass that estimates gravity")
    keep: bool = True

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        if not check_modalities(self, ds, self.modalities):
            return ds
        below_nyquist(self, ds, cutoff=self.cutoff)
        return orientation.vertical_horizontal(ds, self.modalities, self.cutoff, self.keep)


@register_step
class AddTilt(Step):
    """Add pitch / roll angles of each accelerometer.

    Channels: adds a ``tilt`` modality per sensor: ``wrist.acc.{x,y,z}`` -> + ``wrist.tilt.pitch``, ``wrist.tilt.roll``
    (radians).
    """

    SET_LIKE = ("modalities",)
    kind: Literal["add_tilt"] = "add_tilt"
    modalities: list[str] = Field(["acc"], description="Accelerometer modalities whose tilt is added")
    cutoff: float = Field(0.3, gt=0, description="Cut-off (Hz) of the low-pass that estimates gravity")

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        if not check_modalities(self, ds, self.modalities):
            return ds
        below_nyquist(self, ds, cutoff=self.cutoff)
        return orientation.add_tilt(ds, self.modalities, self.cutoff)
