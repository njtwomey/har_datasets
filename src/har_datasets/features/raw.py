"""Raw-signal representations."""

from __future__ import annotations

from collections.abc import Sequence

from har_datasets.core.types import FloatArray
from har_datasets.features.base import WindowFeatures


class Flatten(WindowFeatures):
    """Concatenate every channel's raw samples into one vector.

    Args:
        channel_names: Optional channel names used in :meth:`get_feature_names_out`.
    """

    def __init__(self, channel_names: Sequence[str] | None = None) -> None:
        self.channel_names = channel_names

    def _compute(self, X: FloatArray) -> FloatArray:
        return X.reshape(X.shape[0], -1)

    def _feature_names(self) -> list[str]:
        return [f"{ch}__t{t}" for ch in self.channel_labels() for t in range(self.n_timesteps_)]
