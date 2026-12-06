"""Pool many datasets into one set of windows, so representations can learn from all of them.

A :class:`Pool` does for several datasets what a :class:`~har_datasets.flows.Flow` does for one: every member
dataset is brought into a common space (the same body sites, sensors, sampling rate and label vocabulary, via
:func:`~har_datasets.transforms.harmonise`), passed through the same steps and windowed the same way. The
windows are stacked, with subjects named ``<dataset>:<subject>`` so they stay distinct::

    pool = Pool(sites=["wrist"], modalities=["acc"], fs=25, window=Window(size=2.56, step=1.28, keep_unlabelled=True))
    P = pool(cache=cache)  # every prepared dataset with a wrist accelerometer
    target = pool.member("pamap2", cache=cache)  # one member, same layout and subject names
    features = hd.fit_features(target.labelled(), extractor, folds, pretrain=P)

Uses:

* **unsupervised pre-training** on far more (and unlabelled) data: ``fit_features(..., pretrain=P)``. The
  extractor of fold *k* learns from the whole pool except fold *k*'s test subjects (matched exactly, thanks to
  the dataset prefix), so the evaluation stays subject-independent.
* **cross-dataset evaluation** on labelled windows: ``fit_evaluate(P.labelled(), model, strategy="lodo")`` holds
  out one dataset at a time (with ``classes="common"``, every dataset has the same classes).

Datasets without the requested sites or modalities are skipped (with a note), and so is a dataset that only
re-labels the recordings of another (see :data:`SAME_RECORDINGS`). Each member's windows are cached on their
own, so adding a dataset to a pool only processes that dataset.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from har_datasets.core.cache import Cache, derive
from har_datasets.core.dataset import HARDataset
from har_datasets.core.windows import Windows, concat_windows
from har_datasets.datasets.registry import get_builder, get_info, list_datasets, load
from har_datasets.flows.flow import Ticker, Window
from har_datasets.flows.steps import AnyStep
from har_datasets.logging import logger
from har_datasets.transforms.harmonise import harmonise

#: datasets whose recordings are those of another dataset, re-labelled (pooling both counts the data twice)
SAME_RECORDINGS = {"opportunity_gestures": "opportunity"}


def _cap(ds: HARDataset, hours: float) -> HARDataset:
    """At most ``hours`` of recording, taking sessions round-robin over subjects so all subjects contribute."""
    budget = int(hours * 3600 * ds.fs)
    by_subject: dict[str, list[int]] = {}
    for i, s in enumerate(ds.sessions):
        by_subject.setdefault(s.subject, []).append(i)
    order: list[int] = []
    for k in range(max(len(idx) for idx in by_subject.values())):
        order += [idx[k] for idx in by_subject.values() if k < len(idx)]
    kept, total = [], 0
    for i in order:
        if total >= budget:
            break
        s = ds.sessions[i]
        take = min(len(s), budget - total)
        kept.append(s if take == len(s) else replace(s, data=s.data[:take], labels=s.labels[:take]))
        total += take
    return replace(ds, sessions=tuple(kept))


class Pool(BaseModel):
    """Several datasets in one common space, windowed alike (see the module docstring)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    description: str = ""
    datasets: list[str] | Literal["all"] = Field(
        "all", description="Dataset names, or every prepared (already downloaded) dataset with the sites"
    )
    sites: list[str] = Field(default_factory=lambda: ["wrist"], description="Body sites, e.g. ['wrist']")
    modalities: list[str] = Field(default_factory=lambda: ["acc"], description="Sensor modalities, e.g. ['acc']")
    fs: float = Field(gt=0, description="Common sampling rate (Hz)")
    labels: Literal["coarse"] | None = Field("coarse", description="Label vocabulary: coarse groups, or as is")
    classes: Literal["common"] | list[str] | None = Field(
        None, description="Keep all classes, those every member has ('common'), or a list (others are unlabelled)"
    )
    steps: list[AnyStep] = Field(default_factory=list, description="Steps applied to every harmonised member")
    window: Window | Ticker = Window()
    max_hours: float | None = Field(None, gt=0, description="At most this much recording per dataset")

    def members(self) -> list[str]:
        """The datasets of the pool: those named, or every prepared one that has the sites and modalities."""
        names = list_datasets() if self.datasets == "all" else list(self.datasets)
        out = []
        for name in names:
            if self.datasets == "all" and (name in SAME_RECORDINGS or not get_builder(name).is_prepared()):
                continue
            info = get_info(name)
            have = {(c.site, c.modality) for c in info.channels}
            missing = [(s, m) for s in self.sites for m in self.modalities if (s, m) not in have]
            if missing:
                logger.info("Pool: {} skipped (no {})", name, ", ".join(f"{s}.{m}" for s, m in missing))
                continue
            out.append(name)
        if not out:
            raise ValueError(f"No dataset has {self.sites} x {self.modalities}")
        return out

    def _member_spec(self) -> str:
        return json.dumps(self.model_dump(mode="json", exclude={"description", "datasets", "classes"}))

    def member_key(self, name: str) -> str:
        """Fingerprint of one member's windows (its processed data plus everything applied to it)."""
        return derive(get_builder(name).fingerprint, f"pool-member|{self._member_spec()}")

    def member(self, name: str, cache: Cache | None = None, *, loader: Callable[[str], HARDataset] = load) -> Windows:
        """One member's windows, in the pool's layout and with the pool's subject names (``<name>:<subject>``).

        Args:
            name: Dataset name.
            cache: Optional cache for the windows.
            loader: How to load a dataset by name (default: :func:`har_datasets.load`).

        Returns:
            Fingerprinted windows (unlabelled ones too if the window keeps them; see :meth:`Windows.labelled`).
        """
        key = self.member_key(name)
        recipe = json.dumps({"source": name, "pool_member": json.loads(self._member_spec())})
        if cache is not None and (hit := cache.get_windows(key)) is not None:
            return hit.with_fingerprint(key, recipe)
        ds = harmonise(
            [loader(name)], fs=self.fs, sites=self.sites, modalities=self.modalities, labels=self.labels, classes=None
        )[0]
        for step in self.steps:
            ds = step.apply(ds)
        if self.max_hours is not None:
            ds = _cap(ds, self.max_hours)
        w = self.window(ds)
        w = replace(w, subjects=np.char.add(f"{name}:", w.subjects.astype(str)), splits={})
        w = w.with_fingerprint(key, recipe)
        if cache is not None:
            cache.put_windows(w)
        logger.info("Pool member {}: {}", name, w)
        return w

    def __call__(self, cache: Cache | None = None, *, loader: Callable[[str], HARDataset] = load) -> Windows:
        """The pooled windows of every member (dataset name ``"pool"``), fingerprinted from the members'.

        Args:
            cache: Optional cache (each member's windows are cached on their own).
            loader: How to load a dataset by name.

        Returns:
            The stacked windows.
        """
        names = self.members()
        parts = [self.member(n, cache, loader=loader) for n in names]
        pooled = concat_windows(parts, "pool")
        keep_classes = self._classes(parts)
        if keep_classes is not None:
            y = np.where(np.isin(pooled.y, sorted(keep_classes)), pooled.y, "")
            pooled = replace(pooled, y=y, classes=tuple(sorted(keep_classes)))
            if not self.window.keep_unlabelled:
                pooled = pooled[pooled.y != ""]
        key = derive(";".join(p.fingerprint or "" for p in parts), json.dumps({"classes": self.classes}))
        recipe = json.dumps({"source": names, "pool": self.model_dump(mode="json")})
        logger.info("Pool of {} datasets: {}", len(parts), pooled)
        return pooled.with_fingerprint(key, recipe)

    def _classes(self, parts: list[Windows]) -> set[str] | None:
        if self.classes is None:
            return None
        if self.classes == "common":
            return set.intersection(*({c for c in np.unique(p.y) if c} for p in parts))
        return set(self.classes)
