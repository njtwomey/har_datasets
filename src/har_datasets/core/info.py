"""Typed, validated dataset metadata."""

from __future__ import annotations

from collections.abc import Iterable

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from har_datasets.core.activities import ACTIVITIES
from har_datasets.core.vocabulary import ModalityKind, get_modality, parse_placement


class RemoteFile(BaseModel):
    """A file to download. ``sha256=None`` skips verification (only acceptable while adding a dataset)."""

    model_config = ConfigDict(frozen=True)

    url: str
    filename: str
    sha256: str | None = None
    mirrors: tuple[str, ...] = Field(
        default=(), description="Further URLs tried in order when url fails; the file must still match sha256"
    )


class ChannelSpec(BaseModel):
    """One scalar signal: ``<placement>.<modality>.<axis>``, e.g. ``wrist_right.acc.x``.

    * placement: a body site, optionally with a side (``wrist``, ``wrist_right``, ``thigh_dominant``), or a site
      added with :func:`~har_datasets.core.vocabulary.register_site` (a room such as ``kitchen``);
    * modality: a sensor or derived signal from the vocabulary (``acc``, ``gyro``, ``acc_body``, ..., or one added
      with :func:`~har_datasets.core.vocabulary.register_modality`), or one of them followed by ``_<suffix>``
      (``acc_lp``), as named by a step's ``into``;
    * axis: ``x``, ``y``, ``z`` for tri-axial sensors, or a derived axis (``norm``, ``dx``, ``vertical``, ``pitch``,
      ...), a lead (``lead1``), or ``value`` for a single-valued sensor.
    """

    model_config = ConfigDict(frozen=True)

    placement: str
    modality: str
    axis: str
    unit: str

    @field_validator("placement")
    @classmethod
    def _placement(cls, v: str) -> str:
        """Validate the placement against the vocabulary."""
        parse_placement(v)
        return v

    @field_validator("modality")
    @classmethod
    def _modality(cls, v: str) -> str:
        """Check the modality is in the vocabulary, or derives from one that is (``acc_lp``)."""
        try:
            get_modality(v)
        except KeyError as err:
            raise ValueError(err.args[0]) from None
        return v

    @property
    def name(self) -> str:
        """``<placement>.<modality>.<axis>``."""
        return f"{self.placement}.{self.modality}.{self.axis}"

    @property
    def site(self) -> str:
        """Body site, e.g. ``wrist``."""
        return parse_placement(self.placement)[0]

    @property
    def side(self) -> str | None:
        """Body side (``left``, ``right``, ``dominant``, ...) or None."""
        return parse_placement(self.placement)[1]

    @property
    def kind(self) -> ModalityKind:
        """What the channel is (``"vector"``, ``"scalar"`` or ``"binary"``), from its modality's vocabulary entry."""
        return get_modality(self.modality).kind

    def __str__(self) -> str:
        return self.name


def imu(
    placement: str,
    modalities: Iterable[str] = ("acc", "gyro", "mag"),
    units: dict[str, str] | None = None,
    axes: Iterable[str] = ("x", "y", "z"),
) -> list[ChannelSpec]:
    """Channel specs for a tri-axial IMU at ``placement``. Units default to the canonical ones."""
    units = units or {}
    axes = tuple(axes)
    return [
        ChannelSpec(placement=placement, modality=m, axis=a, unit=units.get(m) or get_modality(m).unit)
        for m in modalities
        for a in axes
    ]


class DatasetInfo(BaseModel):
    """Everything known about a dataset, independent of the data itself."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    title: str
    authors: str
    year: int
    homepage: str
    paper: str | None = None
    citation: str
    license: str | None = None
    fs: float = Field(gt=0, description="Native sampling rate (Hz) of the processed sessions")
    n_subjects: int
    channels: tuple[ChannelSpec, ...]
    #: native label (as a string) -> canonical activity; None marks samples as unlabelled
    labels: dict[str, str | None]
    #: label tracks besides the activity, e.g. the room: task name -> native label (as a string) -> class, None marks
    #: samples as unlabelled (``{"location": {"1": "kitchen", "0": None}}``); see ``HARDataset.tasks``
    tasks: dict[str, dict[str, str | None]] = Field(default_factory=dict)
    files: tuple[RemoteFile, ...]
    #: named predefined splits: split name -> subjects held out for testing
    splits: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    description: str = ""
    notes: str = ""

    @field_validator("labels")
    @classmethod
    def _labels(cls, v: dict[str, str | None]) -> dict[str, str | None]:
        """Check every canonical activity is in the vocabulary."""
        unknown = sorted({a for a in v.values() if a is not None and a not in ACTIVITIES})
        if unknown:
            raise ValueError(f"Activities not in the vocabulary: {unknown}")
        return v

    @model_validator(mode="after")
    def _unique_channels(self) -> DatasetInfo:
        """Reject duplicate channel names."""
        names = [c.name for c in self.channels]
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            raise ValueError(f"Duplicate channels: {dupes}")
        return self

    @property
    def channel_names(self) -> tuple[str, ...]:
        """Names of all channels, in storage order."""
        return tuple(c.name for c in self.channels)

    @property
    def activities(self) -> list[str]:
        """Canonical activities present in the dataset."""
        return sorted({a for a in self.labels.values() if a is not None})

    @property
    def placements(self) -> list[str]:
        """Distinct sensor placements."""
        return sorted({c.placement for c in self.channels})

    @property
    def modalities(self) -> list[str]:
        """Distinct sensor modalities."""
        return sorted({c.modality for c in self.channels})
