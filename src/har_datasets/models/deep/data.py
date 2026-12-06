"""PyTorch datasets and a Lightning data module over :class:`~har_datasets.core.windows.Windows`."""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import lightning as L
import numpy as np
import torch
from numpy.typing import ArrayLike
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from har_datasets.core.types import Float32Array, IntArray
from har_datasets.core.windows import Windows
from har_datasets.logging import logger


class Standardiser:
    """Per-channel standardisation with statistics from training windows.

    Args:
        mean: Per-channel means shaped ``(channels, 1)``.
        std: Per-channel standard deviations shaped ``(channels, 1)``.
    """

    def __init__(self, mean: Float32Array, std: Float32Array) -> None:
        self.mean = mean
        self.std = std

    @classmethod
    def fit(cls, X: ArrayLike) -> Standardiser:
        """Estimate statistics from windows shaped ``(n, channels, time)``."""
        arr = np.asarray(X, dtype=np.float32)
        return cls(arr.mean(axis=(0, 2))[:, None], arr.std(axis=(0, 2))[:, None] + 1e-6)

    def __call__(self, X: ArrayLike) -> Float32Array:
        """Standardise windows."""
        out: Float32Array = ((np.asarray(X, dtype=np.float32) - self.mean) / self.std).astype(np.float32)
        return out


class WindowDataset(Dataset[tuple[Tensor, Tensor]]):
    """Map-style dataset of ``(window, class_index)`` pairs.

    Args:
        X: Windows shaped ``(n, channels, time)`` (already standardised if desired).
        y: Integer class indices shaped ``(n,)``.
        augment: Apply random per-channel scaling (±10%) and Gaussian jitter on access.
    """

    def __init__(self, X: Float32Array, y: IntArray, augment: bool = False) -> None:
        # torch wants writable memory; windows are read-only, so copy only when needed
        self.X = torch.from_numpy(np.require(X, dtype=np.float32, requirements=["C", "W"]))
        self.y = torch.from_numpy(np.require(y, dtype=np.int64, requirements=["C", "W"]))
        self.augment = augment

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int) -> tuple[Tensor, Tensor]:
        x = self.X[i]
        if self.augment:
            x = x * (1 + 0.1 * torch.randn(x.shape[0], 1)) + 0.05 * torch.randn_like(x)
        return x, self.y[i]


class HARDataModule(L.LightningDataModule):
    """Train/val/test loaders over windows, with standardisation fitted on the training split only.

    Validation data is held out *by subject* when subjects are known (so early stopping is not fooled by
    near-duplicate overlapping windows of the same person), otherwise at random, with a warning: overlapping windows
    of one recording then sit on both sides, and validation is optimistic.

    Args:
        X: Windows shaped ``(n, channels, time)``.
        y: Labels (strings or integers).
        subjects: Optional subject id per window, used for a subject-wise validation split.
        classes: Class order; defaults to the sorted unique labels.
        train_idx: Training indices (default: everything not in ``test_idx``).
        test_idx: Optional test indices.
        val_fraction: Fraction of training subjects (or windows) used for validation.
        batch_size: Mini-batch size.
        augment: Augment training windows.
        num_workers: DataLoader workers.
        seed: Seed for the validation split.
    """

    def __init__(
        self,
        X: ArrayLike,
        y: ArrayLike,
        subjects: ArrayLike | None = None,
        classes: Sequence[str] | None = None,
        train_idx: IntArray | None = None,
        test_idx: IntArray | None = None,
        val_fraction: float = 0.15,
        batch_size: int = 128,
        augment: bool = True,
        num_workers: int = 0,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.X = np.asarray(X, dtype=np.float32)
        labels = np.asarray(y).astype(str)
        self.classes = list(classes) if classes is not None else sorted(set(labels.tolist()))
        lookup = {c: i for i, c in enumerate(self.classes)}
        self.targets = np.array([lookup[v] for v in labels], dtype=np.intp)
        self.subjects = None if subjects is None else np.asarray(subjects).astype(str)
        n = len(self.X)
        self.test_idx = np.asarray(test_idx if test_idx is not None else [], dtype=np.intp)
        base = (
            np.asarray(train_idx, dtype=np.intp) if train_idx is not None else np.setdiff1d(np.arange(n), self.test_idx)
        )
        self.train_idx, self.val_idx = self._split_val(base, val_fraction, seed)
        self.batch_size = batch_size
        self.augment = augment
        self.num_workers = num_workers
        self.standardiser = Standardiser.fit(self.X[self.train_idx])
        logger.debug(
            "HARDataModule: train={} val={} test={} classes={} (val by {})",
            len(self.train_idx), len(self.val_idx), len(self.test_idx), len(self.classes),
            "subject" if self.subjects is not None else "window",
        )  # fmt: skip

    @classmethod
    def from_windows(cls, windows: Windows, **kwargs: float | int | bool | IntArray | None) -> HARDataModule:
        """Build from :class:`Windows` (subjects are used for the validation split)."""
        return cls(windows.X, windows.y, subjects=windows.subjects, **kwargs)  # type: ignore[arg-type]

    @property
    def n_channels(self) -> int:
        """Number of input channels."""
        return int(self.X.shape[1])

    def _split_val(self, idx: IntArray, fraction: float, seed: int) -> tuple[IntArray, IntArray]:
        if fraction <= 0 or len(idx) < 2:
            return idx, np.zeros(0, dtype=np.intp)
        rng = np.random.default_rng(seed)
        if self.subjects is not None:
            subjects = np.unique(self.subjects[idx])
            if len(subjects) >= 3:
                n_val = max(1, round(fraction * len(subjects)))
                val_subjects = rng.permutation(subjects)[:n_val]
                is_val = np.isin(self.subjects[idx], val_subjects)
                return idx[~is_val], idx[is_val]
        why = "no subjects were given" if self.subjects is None else f"only {len(subjects)} subject(s)"
        warnings.warn(
            f"Early stopping validates on random windows ({why}; a split by subject needs at least 3): overlapping "
            "windows of one recording fall on both sides, so validation is optimistic. Pass subjects (groups=) or "
            "val_fraction=0.",
            UserWarning,
            stacklevel=3,
        )
        perm = rng.permutation(idx)
        n_val = max(1, int(fraction * len(idx)))
        return np.sort(perm[n_val:]), np.sort(perm[:n_val])

    def _dataset(self, idx: IntArray, augment: bool) -> WindowDataset:
        return WindowDataset(self.standardiser(self.X[idx]), self.targets[idx], augment=augment)

    def _loader(self, idx: IntArray, shuffle: bool, augment: bool) -> DataLoader[tuple[Tensor, Tensor]]:
        return DataLoader(
            self._dataset(idx, augment),
            batch_size=self.batch_size,
            shuffle=shuffle,
            drop_last=shuffle and len(idx) > self.batch_size,
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
        )

    def train_dataloader(self) -> DataLoader[tuple[Tensor, Tensor]]:
        """Shuffled, augmented training batches."""
        return self._loader(self.train_idx, shuffle=True, augment=self.augment)

    def val_dataloader(self) -> DataLoader[tuple[Tensor, Tensor]]:
        """Validation batches (empty if there is no validation split)."""
        return self._loader(self.val_idx, shuffle=False, augment=False)

    def test_dataloader(self) -> DataLoader[tuple[Tensor, Tensor]]:
        """Test batches."""
        return self._loader(self.test_idx, shuffle=False, augment=False)
