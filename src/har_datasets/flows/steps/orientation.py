"""Orientation steps: ``Rotate``, ``RandomRotation``, ``Align`` (every sensor of a device turned together)."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, field_validator

from har_datasets.core.dataset import HARDataset
from har_datasets.flows.steps.base import Step, check_modalities, check_placements, register_step
from har_datasets.transforms import orientation


@register_step
class Rotate(Step):
    """Turn devices by a fixed rotation, every sensor of a device together.

    Every x/y/z (and dx/dy/dz) triad of ``acc``, ``gyro``, ``mag`` and the modalities derived from them (``acc_body``,
    ``acc_lp``, ...) at a placement is multiplied by the same rotation, so the sensors of a device stay consistent
    (see :func:`~har_datasets.transforms.orientation.rotate`). Use it to apply a rotation found once, for example
    by :func:`~har_datasets.transforms.orientation.align`, as part of a flow.

    Channels: names unchanged: ``wrist.acc.{x,y,z}`` -> ``wrist.acc.{x,y,z}``, turned.
    """

    SET_LIKE = ("placements",)
    kind: Literal["rotate"] = "rotate"
    rotation: list[list[float]] = Field(description="3 x 3 rotation matrix, row by row (determinant +1, no mirror)")
    placements: list[str] | None = Field(None, description="Placements to turn (default: every placement)")

    @field_validator("rotation")
    @classmethod
    def _proper(cls, value: list[list[float]]) -> list[list[float]]:
        orientation.as_rotation(value)
        return value

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        check_placements(self, ds, self.placements)
        return orientation.rotate(ds, self.rotation, placements=self.placements)


@register_step
class RandomRotation(Step):
    """Turn each session's (or subject's) devices by a random rotation, as if worn differently every time.

    For testing how much a method depends on how devices are worn, and how well :class:`Align` undoes it. The
    rotation of a group depends only on ``seed``, the group and the placement, so the step is reproducible (and
    cacheable). Every sensor of a device turns together, as in :class:`Rotate`.

    Channels: names unchanged: ``wrist.acc.{x,y,z}`` -> ``wrist.acc.{x,y,z}``, turned.
    """

    SET_LIKE = ("placements",)
    kind: Literal["random_rotation"] = "random_rotation"
    by: Literal["session", "subject", "dataset"] = "session"
    rotations: Literal["any", "cube"] = Field(
        "any", description="'any' rotation, or 'cube': multiples of 90 degrees (axes swapped or inverted)"
    )
    seed: int = Field(0, ge=0)
    placements: list[str] | None = Field(None, description="Placements to turn (default: every placement)")

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        check_placements(self, ds, self.placements)
        random = orientation.Alignment.random(ds, self.by, self.rotations, seed=self.seed, placements=self.placements)
        return random.apply(ds)


@register_step
class Align(Step):
    """Turn each session's (or subject's) devices into the frame most of them share.

    The rotation of each group is estimated from moments that turn with the device (direction of gravity, the
    covariances of the accelerometer and gyroscope) and applied to every sensor of the device: see
    :func:`~har_datasets.transforms.orientation.align`. Every sample is used, labelled or not: a held-out subject's
    rotation must not depend on its annotations. To align one dataset to another (choosing the reference's samples),
    use that function.

    Channels: names unchanged: ``wrist.acc.{x,y,z}`` -> ``wrist.acc.{x,y,z}``, turned.
    """

    SET_LIKE = ("placements",)
    kind: Literal["align"] = "align"
    by: Literal["session", "subject"] = "session"
    rotations: Literal["any", "cube"] = Field(
        "any", description="'any' rotation, or 'cube': multiples of 90 degrees (axes swapped or inverted)"
    )
    placements: list[str] | None = Field(None, description="Placements to align (default: every placement)")
    modalities: list[str] = Field(["acc", "gyro"], description="Modalities to estimate orientation from")

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        check_placements(self, ds, self.placements)
        check_modalities(self, ds, self.modalities)
        alignment = orientation.align(
            ds, by=self.by, rotations=self.rotations, placements=self.placements, modalities=self.modalities
        )
        return alignment.apply(ds)
