"""Scaling: ``Normalise`` (per session or subject)."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from har_datasets.core.dataset import HARDataset
from har_datasets.flows.steps.base import INTO, ValueStep, register_step
from har_datasets.transforms.normalise import normalise as normalise_channels


@register_step
class Normalise(ValueStep):
    """Per-session or per-subject normalisation (``zscore``, ``robust`` or ``minmax``).

    Channels: unchanged, normalised in place (units are kept as the unit of origin); with ``into``, the normalised
    copies are added.
    """

    kind: Literal["normalise"] = "normalise"
    method: Literal["zscore", "robust", "minmax"] = "zscore"
    scope: Literal["session", "subject"] = "session"
    modalities: list[str] | None = None
    into: str | None = Field(None, description=INTO)

    def values(self, ds: HARDataset, modalities: list[str] | None) -> HARDataset:
        """Normalise the channels of ``modalities``."""
        return normalise_channels(ds, self.method, self.scope, modalities)
