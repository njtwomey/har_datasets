"""Typed, validated dataset metadata."""

from __future__ import annotations

from collections.abc import Iterable

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from har_datasets.core.vocabulary import ACTIVITIES, MODALITIES, parse_placement


class RemoteFile(BaseModel):
    """A file to download. ``sha256=None`` skips verification (only acceptable while adding a dataset)."""

    model_config = ConfigDict(frozen=True)

    url: str
    filename: str
    sha256: str | None = None


class ChannelSpec(BaseModel):
    """One scalar signal: ``<placement>.<modality>.<axis>``, e.g. ``wrist_right.acc.x``."""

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
        """Check the modality is in the vocabulary."""
        if v not in MODALITIES:
            raise ValueError(f"Unknown modality {v!r}; expected one of {sorted(MODALITIES)}")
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
        ChannelSpec(placement=placement, modality=m, axis=a, unit=units.get(m, MODALITIES[m]))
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
