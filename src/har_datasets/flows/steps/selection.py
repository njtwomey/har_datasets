"""Steps that keep, drop or rename channels: ``Select``, ``Exclude``, ``Rename``."""

from __future__ import annotations

from dataclasses import replace
from typing import Literal

from har_datasets.core.dataset import PLURALS, HARDataset
from har_datasets.core.info import ChannelSpec
from har_datasets.core.selectors import check_names, is_channel, is_modality, is_placement, is_site
from har_datasets.flows.steps.base import Step, describe, register_step


@register_step
class Select(Step):
    """Keep channels by name, site, placement, modality and/or axis (criteria are combined with AND).

    Channels: kept or dropped, names unchanged. ``Select(sites=["wrist"], modalities=["acc"])`` keeps
    ``wrist_right.acc.{x,y,z}`` (a site matches every side: ``wrist_left``, ``wrist_right``, ...).
    """

    SET_LIKE = ("sites", "placements", "modalities", "axes")  # not channels: their order is the output's
    kind: Literal["select"] = "select"
    sites: list[str] | None = None
    placements: list[str] | None = None
    modalities: list[str] | None = None
    axes: list[str] | None = None
    channels: list[str] | None = None

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step (see :meth:`HARDataset.select <har_datasets.core.dataset.HARDataset.select>`)."""
        return ds.select(
            self.channels, sites=self.sites, placements=self.placements, modalities=self.modalities, axes=self.axes
        )


@register_step
class Exclude(Step):
    """Drop channels matching all given criteria (the complement of :class:`Select`).

    Channels: dropped, names unchanged. ``Exclude(modalities=["mag"])`` drops every magnetometer. Names the
    dataset lacks are ignored with a warning; names that are not in the vocabulary raise.
    """

    SET_LIKE = ("sites", "placements", "modalities", "axes", "channels")
    kind: Literal["exclude"] = "exclude"
    sites: list[str] | None = None
    placements: list[str] | None = None
    modalities: list[str] | None = None
    axes: list[str] | None = None
    channels: list[str] | None = None

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        criteria = {"site": self.sites, "placement": self.placements, "modality": self.modalities, "axis": self.axes}
        known = {"site": is_site, "placement": is_placement, "modality": is_modality, "axis": None}
        for attr, names in criteria.items():
            present = {getattr(c, attr) for c in ds.channels}
            check_names(PLURALS[attr], names, present, known=known[attr], where=describe(self, ds))
        check_names("channels", self.channels, ds.channel_names, known=is_channel, where=describe(self, ds))

        def matches(i: int) -> bool:
            c = ds.channels[i]
            if self.channels is not None and c.name not in self.channels:
                return False
            return all(v is None or getattr(c, k) in v for k, v in criteria.items())

        if all(v is None for v in criteria.values()) and self.channels is None:
            return ds
        keep = [c.name for i, c in enumerate(ds.channels) if not matches(i)]
        return ds.select(keep)


@register_step
class Rename(Step):
    """Rename channels, e.g. ``{"hip_right.acc.x": "waist.acc.x"}`` (units are kept).

    Channels: renamed as mapped; every new name must be valid (a known placement and modality) and unique.
    """

    kind: Literal["rename"] = "rename"
    mapping: dict[str, str]

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        unknown = sorted(set(self.mapping) - set(ds.channel_names))
        if unknown:
            raise KeyError(f"Unknown channels {unknown}")
        channels = []
        for c in ds.channels:
            placement, modality, axis = self.mapping.get(c.name, c.name).split(".")
            channels.append(ChannelSpec(placement=placement, modality=modality, axis=axis, unit=c.unit))
        names = [c.name for c in channels]
        if len(set(names)) != len(names):
            raise ValueError("Rename produced duplicate channel names")
        return replace(ds, channels=tuple(channels))
