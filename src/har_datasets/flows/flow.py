"""A :class:`Flow`: steps applied in order, then windowing, with optional content-addressed caching."""

from __future__ import annotations

import json
from typing import Any, Literal

import pandas as pd
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializationInfo,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)

from har_datasets.core.cache import Cache
from har_datasets.core.dataset import HARDataset
from har_datasets.core.fingerprint import derive, fingerprinting, json_floats
from har_datasets.core.windows import Windows
from har_datasets.flows.steps import AnyStep, Resample, Select
from har_datasets.logging import logger
from har_datasets.transforms.windowing import Anchor, Scale, make_multiscale_windows, make_windows


class Window(BaseModel):
    """Windowing parameters (see :func:`~har_datasets.transforms.windowing.make_windows`).

    The stride defaults to 1.28 s whatever the size (half of the default 2.56 s windows), so ``Window(size=10)``
    overlaps its windows by 87%: pass ``step`` too, or ``step=None`` for windows that do not overlap.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", ser_json_inf_nan="strings")

    size: float = Field(2.56, gt=0, description="Window length in seconds")
    step: float | None = Field(
        1.28, gt=0, description="Stride in seconds (default 1.28 s, whatever the size; None: the size, so no overlap)"
    )
    label: Literal["mode", "center"] = "mode"
    min_purity: float = Field(0.0, ge=0, le=1)
    keep_unlabelled: bool = Field(False, description='Keep unlabelled windows (label ""), e.g. for pre-training')

    @model_serializer(mode="wrap")
    def _compact(self, handler: SerializerFunctionWrapHandler, info: SerializationInfo) -> dict[str, Any]:
        """Leave ``keep_unlabelled`` out unless set; for a cache key, ``step=None`` is written as ``size``."""
        data = _drop_default(handler(self), "keep_unlabelled", self.keep_unlabelled)
        if fingerprinting(info) and data.get("step") is None:
            data["step"] = data["size"]  # the same windows
        return json_floats(data) if info.mode_is_json() else data

    def __call__(self, ds: HARDataset) -> Windows:
        """Window the dataset; the windows' fingerprint derives from the dataset's."""
        windows = make_windows(
            ds, self.size, self.step, label=self.label, min_purity=self.min_purity, keep_unlabelled=self.keep_unlabelled
        )
        return windows.with_fingerprint(derive(ds.fingerprint, self) if ds.fingerprint else None)


class Ticker(BaseModel):
    """Multi-scale windowing: windows of several lengths anchored to a common clock.

    A tick fires every ``every`` seconds; at each tick one window per scale is cut, placed by ``anchor`` (by
    default ending at the tick, so a ``[1, 5, 20]`` ticker sees the last 1, 5 and 20 seconds). The result has one
    row per tick: ``X`` is the label scale and ``views`` the others (see
    :func:`~har_datasets.transforms.windowing.make_multiscale_windows`)::

        Flow(steps=[...], window=Ticker(every=1.0, scales=[1, 5, Scale(size=20, fs=10)]))

    Numbers in ``scales`` are shorthand for ``Scale(size=...)``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", ser_json_inf_nan="strings")

    every: float = Field(gt=0, description="Tick period in seconds")
    scales: list[Scale] = Field(min_length=1, description="Window lengths (seconds) or Scale objects")
    anchor: Anchor = Field(
        "end", description="Where windows sit relative to their tick: 'end' (only the past: causal), 'center', 'start'"
    )
    label: Literal["mode", "anchor"] = "mode"
    label_scale: str | None = Field(None, description="Scale whose window labels the tick (default: shortest)")
    min_purity: float = Field(0.0, ge=0, le=1)
    pad: bool = Field(False, description="Keep ticks whose windows overhang a session, repeating edge values")
    keep_unlabelled: bool = Field(False, description='Keep unlabelled ticks (label ""), e.g. for pre-training')

    @model_serializer(mode="wrap")
    def _compact(self, handler: SerializerFunctionWrapHandler, info: SerializationInfo) -> dict[str, Any]:
        """Leave ``keep_unlabelled`` out unless set, so fingerprints from before it existed stay valid."""
        data = _drop_default(handler(self), "keep_unlabelled", self.keep_unlabelled)
        return json_floats(data) if info.mode_is_json() else data

    @field_validator("scales", mode="before")
    @classmethod
    def _numbers_are_sizes(cls, value: object) -> object:
        """Accept plain numbers as window lengths."""
        if isinstance(value, list | tuple):
            return [{"size": v} if isinstance(v, int | float) else v for v in value]
        return value

    @model_validator(mode="after")
    def _check_names(self) -> Ticker:
        """Scales must have distinct lengths, and the label scale must be one of them."""
        names = [s.name for s in self.scales]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate scales: {names}")
        if self.label_scale is not None and self.label_scale not in names:
            raise ValueError(f"label_scale {self.label_scale!r} is not one of {names}")
        return self

    def __call__(self, ds: HARDataset) -> Windows:
        """Cut the multi-scale windows; their fingerprint derives from the dataset's."""
        windows = make_multiscale_windows(
            ds, self.every, self.scales, anchor=self.anchor, label=self.label, label_scale=self.label_scale,
            min_purity=self.min_purity, pad=self.pad, keep_unlabelled=self.keep_unlabelled,
        )  # fmt: skip
        return windows.with_fingerprint(derive(ds.fingerprint, self) if ds.fingerprint else None)


def _drop_default(data: dict[str, Any], key: str, value: bool) -> dict[str, Any]:
    if not value:
        data.pop(key, None)
    return data


def _default_steps() -> list[AnyStep]:
    return [Select(modalities=["acc", "gyro"]), Resample(fs=50)]


class Flow(BaseModel):
    """``steps`` applied in order, then ``window`` (fixed-length :class:`Window` or multi-scale :class:`Ticker`).

    ``description`` is documentation only: it is not part of any cache key.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", ser_json_inf_nan="strings")

    description: str = ""
    steps: list[AnyStep] = Field(default_factory=_default_steps)
    window: Window | Ticker = Window()

    def recipe(self, source: str) -> str:
        """How this flow makes windows from the dataset ``source``, as JSON (kept on the windows, and in reports)."""
        return json.dumps({"source": source, "flow": self.model_dump(mode="json")})

    def fingerprints(self, source: str) -> list[str]:
        """Cache keys along the flow: the source, the result of each step, then the windows."""
        keys = [source]
        for step in self.steps:
            keys.append(derive(keys[-1], step))
        keys.append(derive(keys[-1], self.window))
        return keys

    def trace(self, ds: HARDataset, cache: Cache | None = None) -> pd.DataFrame:
        """What every step does to the channels: one row for the input, then one per step.

        Columns: ``step`` (its kind), ``channels`` (how many after it), ``added`` and ``removed`` (channel names),
        ``fs`` and ``sessions``. A step that only changes values adds and removes nothing.

        Args:
            ds: Input dataset.
            cache: Optional cache: step results already computed are reused, new ones stored (as :meth:`transform`).

        Returns:
            The trace, one row per step.
        """
        keys = self.fingerprints(ds.fingerprint) if cache is not None and ds.fingerprint is not None else None
        rows = [{"step": "(input)", "channels": len(ds.channels), "added": [], "removed": [], "fs": ds.fs,
                 "sessions": len(ds.sessions)}]  # fmt: skip
        for i, step in enumerate(self.steps):
            before = ds.channel_names
            hit = cache.get_dataset(keys[i + 1]) if cache is not None and keys is not None else None
            ds = hit if hit is not None else step.apply(ds)
            if cache is not None and hit is None:
                cache.put_dataset(ds)
            rows.append({
                "step": step.kind, "channels": len(ds.channels),
                "added": [c for c in ds.channel_names if c not in before],
                "removed": [c for c in before if c not in ds.channel_names],
                "fs": ds.fs, "sessions": len(ds.sessions),
            })  # fmt: skip
        return pd.DataFrame(rows)

    def transform(self, ds: HARDataset, cache: Cache | None = None) -> HARDataset:
        """Apply the steps (without windowing).

        Args:
            ds: Input dataset.
            cache: Optional cache; with a fingerprinted input, the longest already-computed prefix of the steps
                is reused and every newly computed step result is stored.

        Returns:
            The transformed dataset.
        """
        steps = list(self.steps)
        start = 0
        if cache is not None and ds.fingerprint is not None:
            keys = self.fingerprints(ds.fingerprint)
            for i in range(len(steps), 0, -1):
                hit = cache.get_dataset(keys[i])
                if hit is not None:
                    logger.info("Flow on {}: reusing cached result of the first {} step(s)", ds.name, i)
                    ds, start = hit, i
                    break
        for step in steps[start:]:
            ds = step.apply(ds)
            logger.debug("after {}: {}", step, ds)
            if cache is not None:
                cache.put_dataset(ds)
        return ds

    def __call__(self, ds: HARDataset, cache: Cache | None = None) -> Windows:
        """Apply the steps and window the result, reusing cached results when a cache is given."""
        if cache is not None and ds.fingerprint is not None:
            hit = cache.get_windows(self.fingerprints(ds.fingerprint)[-1])
            if hit is not None:
                logger.info("Flow on {}: windows cached", ds.name)
                recipe = self.recipe(ds.name)
                return hit if hit.recipe == recipe else hit.with_fingerprint(hit.fingerprint, recipe)
        windows = self.window(self.transform(ds, cache))
        windows = windows.with_fingerprint(windows.fingerprint, self.recipe(ds.name))
        if cache is not None:
            cache.put_windows(windows)
        logger.info("Flow on {} -> {}", ds.name, windows)
        return windows


Flow.model_rebuild()
