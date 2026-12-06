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

Datasets come with their own licences: pooling warns (``UserWarning``) when the members' licences differ or one of
them allows non-commercial use only, since what you may do with the pool is limited by the strictest of them.
"""

from __future__ import annotations

import json
import re
import warnings
from collections.abc import Callable
from dataclasses import replace
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

from har_datasets.core.cache import Cache
from har_datasets.core.dataset import HARDataset
from har_datasets.core.fingerprint import FINGERPRINT_CONTEXT, derive
from har_datasets.core.selectors import check_names, is_activity
from har_datasets.core.windows import Windows, concat_windows
from har_datasets.datasets.registry import get_builder, get_info, list_datasets, load
from har_datasets.flows.flow import Ticker, Window
from har_datasets.flows.steps import AnyStep
from har_datasets.logging import logger
from har_datasets.transforms.harmonise import harmonise

#: datasets whose recordings are those of another dataset, re-labelled (pooling both counts the data twice)
SAME_RECORDINGS: dict[str, str] = {}
#: licences that allow non-commercial use only (Creative Commons NC, the UK's non-commercial licences, ...)
NON_COMMERCIAL = re.compile(r"\bNC\b|non[- ]?commercial", re.IGNORECASE)


def licence_warning(licences: dict[str, str | None]) -> str | None:
    """What to say about pooling datasets with these licences (dataset -> licence), or None if nothing.

    Example:
        >>> licence_warning({"a": "CC BY 4.0", "b": "CC BY 4.0"}) is None
        True
        >>> "b allows non-commercial use only" in licence_warning({"a": "CC BY 4.0", "b": "CC BY-NC-SA 4.0"})
        True
    """
    distinct = {lic or "unknown" for lic in licences.values()}
    restricted = [name for name, lic in licences.items() if lic and NON_COMMERCIAL.search(lic)]
    if len(distinct) <= 1 and not restricted:
        return None
    listed = "; ".join(f"{name}: {lic or 'unknown'}" for name, lic in licences.items())
    parts = [f"The pooled datasets have different licences ({listed})" if len(distinct) > 1 else f"Licence: {listed}"]
    if restricted:
        parts.append(f"{', '.join(restricted)} allow{'s' if len(restricted) == 1 else ''} non-commercial use only")
    return ", and ".join(parts) + ": the pool may only be used as the strictest of them allows"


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
        kept.append(s if take == len(s) else s.take(slice(0, take)))
        total += take
    return replace(ds, sessions=tuple(kept))


class Pool(BaseModel):
    """Several datasets in one common space, windowed alike (see the module docstring)."""

    model_config = ConfigDict(frozen=True, extra="forbid", ser_json_inf_nan="strings")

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

    @field_validator("classes")
    @classmethod
    def _known_classes(cls, value: Literal["common"] | list[str] | None) -> Literal["common"] | list[str] | None:
        """Listed classes must be activities or coarse groups of the vocabulary (a typo would silently drop them)."""
        if isinstance(value, list):
            unknown = [c for c in value if not is_activity(c)]
            if unknown:
                raise ValueError(f"Unknown classes {unknown}: not activities or coarse groups of the vocabulary")
        return value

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

    def _member_spec(self, *, key: bool = False) -> dict[str, Any]:
        """What is applied to every member, as JSON (with ``key``: as cache keys see it)."""
        exclude = {"description", "datasets", "classes"}
        context = FINGERPRINT_CONTEXT if key else None
        spec: dict[str, Any] = self.model_dump(mode="json", exclude=exclude, context=context)
        return spec

    def member_key(self, name: str, source: str | None = None) -> str:
        """Fingerprint of one member's windows (its processed data plus everything applied to it).

        Args:
            name: Dataset name.
            source: Fingerprint of the member's data (default: that of the registry's builder, as :func:`load` gives).
        """
        root = source if source is not None else get_builder(name).fingerprint
        spec = json.dumps(self._member_spec(key=True), sort_keys=True, separators=(",", ":"))
        return derive(root, f"pool-member|{spec}")

    def member(self, name: str, cache: Cache | None = None, *, loader: Callable[[str], HARDataset] = load) -> Windows:
        """One member's windows, in the pool's layout and with the pool's subject names (``<name>:<subject>``).

        Args:
            name: Dataset name.
            cache: Optional cache for the windows.
            loader: How to load a dataset by name (default: :func:`har_datasets.load`). The cache key derives from
                the fingerprint of what it returns, so another loader never gets the default loader's windows (nor
                windows of a loader whose data has no fingerprint: those are not cached).

        Returns:
            Windows (unlabelled ones too if the window keeps them; see :meth:`Windows.labelled`), fingerprinted unless
            the loader's data has no fingerprint.
        """
        recipe = json.dumps({"source": name, "pool_member": self._member_spec()})
        ds: HARDataset | None = None
        if loader is load:
            key: str | None = self.member_key(name)
        else:
            ds = loader(name)
            key = self.member_key(name, ds.fingerprint) if ds.fingerprint is not None else None
            if key is None and cache is not None:
                logger.warning(
                    "Pool member {}: the loader's data has no fingerprint, so its windows are not cached", name
                )
        if cache is not None and key is not None and (hit := cache.get_windows(key)) is not None:
            return hit.with_fingerprint(key, recipe)
        raw = ds if ds is not None else loader(name)
        if self.max_hours is not None:  # before anything else: the rest of the dataset need not be processed
            raw = _cap(raw, self.max_hours)
        ds = harmonise(
            [raw], fs=self.fs, sites=self.sites, modalities=self.modalities, labels=self.labels, classes=None
        )[0]
        for step in self.steps:
            ds = step.apply(ds)
        w = self.window(ds)
        w = replace(w, subjects=np.char.add(f"{name}:", w.subjects.astype(str)), splits={})
        w = w.with_fingerprint(key, recipe)
        if cache is not None and key is not None:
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
        message = licence_warning({n: get_info(n).license for n in names})
        if message:
            warnings.warn(message, UserWarning, stacklevel=2)
        parts = [self.member(n, cache, loader=loader) for n in names]
        pooled = concat_windows(parts, "pool")
        keep_classes = self._classes(parts)
        if keep_classes is not None:
            y = np.where(np.isin(pooled.y, sorted(keep_classes)), pooled.y, "")
            pooled = replace(pooled, y=y, classes=tuple(sorted(keep_classes)))
            if not self.window.keep_unlabelled:
                pooled = pooled[pooled.y != ""]
        fingerprints = [p.fingerprint for p in parts]
        key = None
        if all(fp is not None for fp in fingerprints):
            classes = sorted(self.classes) if isinstance(self.classes, list) else self.classes
            key = derive(";".join(str(fp) for fp in fingerprints), json.dumps({"classes": classes}))
        recipe = json.dumps({"source": names, "pool": self.model_dump(mode="json")})
        logger.info("Pool of {} datasets: {}", len(parts), pooled)
        return pooled.with_fingerprint(key, recipe)

    def _classes(self, parts: list[Windows]) -> set[str] | None:
        if self.classes is None:
            return None
        if self.classes == "common":
            return set.intersection(*({c for c in np.unique(p.y) if c} for p in parts))
        present = {c for p in parts for c in p.classes}
        check_names("classes", self.classes, present, known=is_activity, where="Pool")
        return set(self.classes)
