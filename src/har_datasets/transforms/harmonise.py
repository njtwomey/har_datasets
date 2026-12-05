"""Bring several datasets into a common space so models can be trained on one and tested on another."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace

from har_datasets.core.dataset import HARDataset
from har_datasets.core.info import ChannelSpec
from har_datasets.logging import logger

#: preference order when a dataset has the requested site on more than one side
SIDE_PREFERENCE = ("dominant", "right", None, "left", "nondominant")


def harmonise(
    datasets: Sequence[HARDataset],
    *,
    fs: float,
    sites: Iterable[str],
    modalities: Iterable[str] = ("acc",),
    labels: str | Mapping[str, str | None] | None = "coarse",
    classes: Iterable[str] | str | None = "common",
    placements: Mapping[str, Mapping[str, str]] | None = None,
) -> list[HARDataset]:
    """Return copies of ``datasets`` with identical sampling rate, channel layout and label space.

    * Channels: for every requested ``site`` and ``modality`` the x/y/z axes are kept and renamed to
      ``<site>.<modality>.<axis>`` (side dropped). When a dataset has the site on several sides, the
      first of :data:`SIDE_PREFERENCE` wins; override per dataset with
      ``placements={"pamap2": {"wrist": "wrist_dominant"}}``.
    * Labels: ``"coarse"`` maps activities to their coarse group; a dict is applied with
      :meth:`HARDataset.relabel`.
    * Classes: ``"common"`` keeps only classes present in every dataset, a list keeps those, ``None``
      keeps everything.

    Note that sensor orientation conventions still differ between datasets; orientation-invariant
    channels (see :func:`har_datasets.transforms.add_magnitude`) are often more transferable.
    """
    sites = list(sites)
    modalities = list(modalities)
    placements = placements or {}
    out = []
    for ds in datasets:
        chosen = []
        for site in sites:
            placement = placements.get(ds.name, {}).get(site) or _choose_placement(ds, site)
            logger.debug("{}: site {} -> placement {}", ds.name, site, placement)
            names = [f"{placement}.{m}.{axis}" for m in modalities for axis in "xyz"]
            missing = [n for n in names if n not in ds.channel_names]
            if missing:
                raise ValueError(f"{ds.name} has no channels {missing}")
            chosen += names
        sub = ds.select(chosen)
        renamed = tuple(
            ChannelSpec(placement=c.site, modality=c.modality, axis=c.axis, unit=c.unit) for c in sub.channels
        )
        sub = replace(sub, channels=renamed).resample(fs)
        out.append(sub.relabel(labels) if labels is not None else sub)

    keep = _resolve_classes(out, classes)
    if keep is not None:
        out = [d.filter(classes=sorted(keep & set(d.classes))) for d in out]
        out = [d.relabel({c: c for c in d.classes}) for d in out]
    logger.info("Harmonised {} datasets: classes={}", len(out), sorted(keep) if keep is not None else "all")
    return out


def _resolve_classes(datasets: Sequence[HARDataset], classes: Iterable[str] | str | None) -> set[str] | None:
    """Turn the ``classes`` argument of :func:`harmonise` into a set (None = keep all)."""
    if classes == "common":
        return set.intersection(*(set(d.classes) for d in datasets))
    if classes is None:
        return None
    return {classes} if isinstance(classes, str) else set(classes)


def _choose_placement(ds: HARDataset, site: str) -> str:
    """Pick the placement for ``site`` following :data:`SIDE_PREFERENCE`."""
    available = {c.placement: c.side for c in ds.channels if c.site == site}
    if not available:
        raise ValueError(f"{ds.name} has no sensor at site {site!r} (has {sorted({c.site for c in ds.channels})})")
    return sorted(available, key=lambda p: SIDE_PREFERENCE.index(available[p]))[0]
