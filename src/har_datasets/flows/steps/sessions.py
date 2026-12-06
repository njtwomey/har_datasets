"""Steps on sessions and labels: ``Filter``, ``Relabel``, ``Task``, ``Trim``, ``DropUnlabelled``."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from har_datasets.core.dataset import ACTIVITY, HARDataset
from har_datasets.core.selectors import check_names, is_activity
from har_datasets.flows.steps.base import Step, describe, register_step
from har_datasets.transforms import cleaning


@register_step
class Filter(Step):
    """Keep sessions by subject or session metadata (e.g. ``{"scenario": "ideal"}``).

    Channels: unchanged (sessions are dropped). Subjects or metadata keys the dataset lacks are ignored with a
    warning; a filter that keeps no session at all raises.
    """

    SET_LIKE = ("subjects",)
    kind: Literal["filter"] = "filter"
    subjects: list[str] | None = None
    where: dict[str, str | list[str]] | None = None
    min_duration: float | None = Field(None, gt=0, description="Drop sessions shorter than this many seconds")

    def _canonical(self, data: dict[str, Any]) -> dict[str, Any]:
        """As for every step, and the values allowed for each metadata key are sorted too."""
        data = super()._canonical(data)
        if isinstance(data.get("where"), dict):
            data["where"] = {k: sorted(v) if isinstance(v, list) else v for k, v in data["where"].items()}
        return data

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step.

        Raises:
            ValueError: If no session is left.
        """
        if self.subjects is not None or self.where is not None:
            where = describe(self, ds)
            check_names("subjects", self.subjects, ds.subjects, known=None, where=where)
            keys = {k for s in ds.sessions for k in s.meta}
            check_names("metadata keys", sorted(self.where or {}), keys, known=None, where=where)
            before = len(ds.sessions)
            ds = ds.filter(subjects=self.subjects, where=self.where)
            if before and not ds.sessions:
                raise ValueError(f"{where}: no session matches subjects={self.subjects}, where={self.where}")
        return cleaning.min_duration(ds, self.min_duration) if self.min_duration else ds


@register_step
class Relabel(Step):
    """Map labels: ``"coarse"`` groups or a mapping (missing classes are kept; null drops), then keep ``classes``.

    Channels: unchanged. Labels have names too: each dataset maps its native labels to the activity vocabulary
    (``arms_frontal_elevation``, ...), and ``"coarse"`` maps those to groups (``exercise``, ...).

    The labels mapped are the target's (the activity, unless a :class:`Task` step chose another), or those of
    ``task``: ``Relabel(task="location", mapping={"bed1": "bedroom", "bed2": "bedroom"})`` merges rooms and
    leaves the target as it was. Without a ``mapping``, activities are mapped to their coarse groups and the labels
    of any other task are left as they are, so ``Relabel(task="location", classes=["hall"])`` keeps one room.
    ``unlabelled`` gives the samples without a label a class: ``Relabel(task="gestures", unlabelled="null")`` adds
    Opportunity's null class (the time between gestures). Samples the mapping sends to null stay unlabelled.

    Class names (the mapping's keys and ``classes``) are checked: an activity that is not in the vocabulary raises,
    and a known class this dataset lacks is ignored with a warning.
    """

    OMIT_DEFAULT = ("task", "unlabelled")
    SET_LIKE = ("classes",)
    kind: Literal["relabel"] = "relabel"
    mapping: Literal["coarse"] | dict[str, str | None] | None = Field(
        None, description="'coarse', a mapping, or None: 'coarse' for the activity, no mapping for other tasks"
    )
    classes: list[str] | None = None
    task: str | None = Field(None, description="Map this task's labels (default: the target's, usually the activity)")
    unlabelled: str | None = Field(
        None, min_length=1, description="A class for the samples without a label, e.g. 'null' (default: none)"
    )

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        target = ds.target
        if self.task is not None:
            ds = ds.task(self.task)
        known = is_activity if ds.target == ACTIVITY else None
        where = describe(self, ds)
        mapping = self.mapping
        if mapping is None:
            mapping = "coarse" if ds.target == ACTIVITY else {}
        if isinstance(mapping, dict):
            check_names("classes", sorted(mapping), ds.classes, known=known, where=where)
        ds = ds.relabel(mapping, unlabelled=self.unlabelled)
        if self.classes is not None:
            check_names("classes", self.classes, ds.classes, known=known, where=where)
            ds = ds.filter(classes=[c for c in self.classes if c in ds.classes])
        return ds.task(target)


@register_step
class Task(Step):
    """Make another task the target: ``Task(name="location")`` for the room, next to the activity.

    For datasets with several label tracks (see :attr:`HARDataset.tasks <har_datasets.core.dataset.HARDataset.tasks>`).
    The target's labels are what :class:`Relabel`, :class:`DropUnlabelled` and windowing use: windows are labelled
    by every task, but ``y`` is the target's and only its unlabelled windows are dropped. The previous target is
    kept as another task (``Windows.task`` switches back). See :meth:`~har_datasets.core.dataset.HARDataset.task`.

    Channels: unchanged.
    """

    kind: Literal["task"] = "task"
    name: str = Field(description="The task to make the target, e.g. 'location' (or 'activity' to switch back)")

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        return ds.task(self.name)


@register_step
class Trim(Step):
    """Drop ``start`` / ``end`` seconds from every session (device handling at the edges).

    Channels: unchanged.
    """

    kind: Literal["trim"] = "trim"
    start: float = Field(0.0, ge=0)
    end: float = Field(0.0, ge=0)

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step.

        Raises:
            ValueError: If every session is shorter than ``start + end`` (nothing would be left).
        """
        out = cleaning.trim(ds, self.start, self.end)
        if ds.sessions and not out.n_samples:
            longest = max(len(s) for s in ds.sessions) / ds.fs
            raise ValueError(
                f"{describe(self, ds)}: trimming {self.start:g} s + {self.end:g} s leaves nothing (the longest session "
                f"lasts {longest:g} s)"
            )
        return out


@register_step
class DropUnlabelled(Step):
    """Cut out unlabelled stretches longer than ``max_gap`` seconds, splitting sessions around them.

    Channels: unchanged.
    """

    kind: Literal["drop_unlabelled"] = "drop_unlabelled"
    max_gap: float = Field(0.0, ge=0)

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        return cleaning.drop_unlabelled(ds, self.max_gap)
