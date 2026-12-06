"""Branching: ``Union`` runs several branches of steps on the same input and concatenates their channels."""

from __future__ import annotations

from typing import Literal

from har_datasets.core.dataset import HARDataset
from har_datasets.flows.steps.base import AnyStep, Step, concat_channels, register_step


@register_step
class Union(Step):
    """Run several branches on the same input and concatenate their channels.

    Every branch starts from the same dataset; their outputs must keep the same sessions, row for row: the same
    sampling rate, session lengths, subjects, metadata and labels. Steps that cut, resample or relabel belong before
    the union (a branch that trims or relabels on its own is refused).

    Channels: every branch's, in order. Names must not collide across branches: to keep a raw and a processed
    version of the same channels, give the processed one another modality (``into``, or ``Rename``).

    Example: raw gyroscope alongside body/gravity-separated accelerometer::

        Union(branches=[[Select(modalities=["gyro"])], [Select(modalities=["acc"]), SeparateGravity()]])
    """

    kind: Literal["union"] = "union"
    branches: list[list[AnyStep]]

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply each branch and concatenate the resulting channels."""
        outs = []
        for branch in self.branches:
            out = ds
            for step in branch:
                out = step.apply(out)
            outs.append(out)
        return concat_channels(outs)
