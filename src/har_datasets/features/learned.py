"""Learned features: representations fitted to training windows, then applied to any window.

Unlike every other extractor in this package these are *stateful*: what they compute depends on the windows
they were fitted on. :func:`~har_datasets.evaluation.fit_evaluate` therefore fits them inside each outer fold,
on that fold's training subjects only, and caches the fitted extractor by those subjects, so the same fold
reuses it and a different fold never does.

* :class:`SparseCodingFeatures`: a dictionary of short multichannel motion patterns ("atoms"); each window is
  described by how strongly each atom is used along it (patch-wise sparse coding, a cheap stand-in for
  convolutional sparse coding)
* ``har_datasets.models.deep.ConvAutoencoderFeatures`` (torch extra): the bottleneck of a 1D convolutional
  autoencoder
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Self

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import MiniBatchDictionaryLearning
from sklearn.utils import Tags

from har_datasets.core.types import FloatArray, StrArray
from har_datasets.features.base import check_windows


class SparseCodingFeatures(TransformerMixin, BaseEstimator):  # type: ignore[misc]
    """Sparse codes of short multichannel patches over a dictionary learned from the training windows.

    Fitting standardises each channel, cuts random patches of ``patch`` seconds (all channels together, so an
    atom is a short 3D movement, not one axis at a time) and learns ``n_atoms`` unit-norm atoms with mini-batch
    dictionary learning. Transforming slides the same patch along each window (stride ``stride`` seconds),
    codes every patch with at most ``n_nonzero`` atoms (orthogonal matching pursuit) and averages each atom's
    positive and negative coefficients separately over the window (an atom and its mirror image are different
    movements: with gravity in the data, the sign often tells postures apart). Output: ``2 * n_atoms`` features.

    Args:
        n_atoms: Dictionary size.
        patch: Patch (atom) length in seconds.
        stride: Patch stride in seconds when transforming.
        fs: Sampling rate of the windows (injected by flows and feature specs).
        alpha: Sparsity penalty while learning the dictionary.
        n_nonzero: Atoms used per patch when coding.
        max_patches: Patches sampled from the training windows to learn the dictionary.
        max_iter: Passes over the sampled patches.
        random_state: Seed for patch sampling and dictionary learning.
        channel_names: Unused; accepted for a uniform extractor interface.

    Attributes:
        mean_, scale_: Per-channel standardisation from the training windows, shaped ``(channels, 1)``.
        dictionary_: The fitted :class:`~sklearn.decomposition.MiniBatchDictionaryLearning`.
    """

    def __init__(
        self,
        n_atoms: int = 64,
        patch: float = 0.5,
        stride: float = 0.25,
        fs: float = 50.0,
        alpha: float = 1.0,
        n_nonzero: int = 3,
        max_patches: int = 20_000,
        max_iter: int = 10,
        random_state: int = 0,
        channel_names: Sequence[str] | None = None,
    ) -> None:
        self.n_atoms = n_atoms
        self.patch = patch
        self.stride = stride
        self.fs = fs
        self.alpha = alpha
        self.n_nonzero = n_nonzero
        self.max_patches = max_patches
        self.max_iter = max_iter
        self.random_state = random_state
        self.channel_names = channel_names

    def __sklearn_tags__(self) -> Tags:
        """Declare that 3D input is accepted."""
        tags: Tags = super().__sklearn_tags__()
        tags.input_tags.three_d_array = True
        return tags

    @property
    def patch_length(self) -> int:
        """Patch length in samples."""
        return max(2, round(self.patch * self.fs))

    def _standardise(self, X: ArrayLike) -> FloatArray:
        arr = check_windows(X)
        out: FloatArray = (arr - self.mean_) / self.scale_
        return out

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> Self:
        """Learn the dictionary from random patches of the windows (labels are ignored)."""
        arr = check_windows(X)
        P = self.patch_length
        if arr.shape[2] < P:
            raise ValueError(f"Windows of {arr.shape[2]} samples are shorter than the {P}-sample patch")
        self.mean_ = arr.mean(axis=(0, 2))[:, None]
        self.scale_ = arr.std(axis=(0, 2))[:, None] + 1e-8
        Z = (arr - self.mean_) / self.scale_
        rng = np.random.default_rng(self.random_state)
        m = min(self.max_patches, arr.shape[0] * (arr.shape[2] - P + 1))
        windows = rng.integers(arr.shape[0], size=m)
        offsets = rng.integers(arr.shape[2] - P + 1, size=m)
        patches = sliding_window_view(Z, P, axis=2)[windows, :, offsets]  # (m, channels, P)
        self.dictionary_ = MiniBatchDictionaryLearning(
            n_components=self.n_atoms, alpha=self.alpha, batch_size=256, max_iter=self.max_iter,
            transform_algorithm="omp", transform_n_nonzero_coefs=self.n_nonzero, random_state=self.random_state,
        ).fit(patches.reshape(m, -1))  # fmt: skip
        self.n_channels_ = int(arr.shape[1])
        return self

    @property
    def atoms_(self) -> FloatArray:
        """The learned atoms, shaped ``(n_atoms, channels, patch_length)`` (standardised units)."""
        atoms: FloatArray = self.dictionary_.components_.reshape(self.n_atoms, self.n_channels_, self.patch_length)
        return atoms

    def _starts(self, length: int) -> np.ndarray:
        """Patch start samples: every ``stride``, plus one ending exactly at the window end."""
        P, S = self.patch_length, max(1, round(self.stride * self.fs))
        starts = np.arange(0, length - P + 1, S)
        return starts if starts[-1] == length - P else np.append(starts, length - P)

    def _codes(self, Z: FloatArray) -> FloatArray:
        """Sparse codes of every patch: ``(n, n_patches, n_atoms)``."""
        patches = sliding_window_view(Z, self.patch_length, axis=2)[:, :, self._starts(Z.shape[2])]
        n, n_patches = patches.shape[0], patches.shape[2]
        flat = patches.transpose(0, 2, 1, 3).reshape(n * n_patches, -1)
        codes: FloatArray = self.dictionary_.transform(flat).reshape(n, n_patches, self.n_atoms)
        return codes

    def codes(self, X: ArrayLike) -> FloatArray:
        """Sparse codes of every patch of every window: ``(n_windows, n_patches, n_atoms)``."""
        return self._codes(self._standardise(X))

    def transform(self, X: ArrayLike) -> FloatArray:
        """Per-atom mean positive and mean negative coefficient over each window: ``(n_windows, 2 * n_atoms)``."""
        Z = self._standardise(X)
        out = np.empty((Z.shape[0], 2 * self.n_atoms))
        for a in range(0, Z.shape[0], 2048):
            codes = self._codes(Z[a : a + 2048])
            out[a : a + 2048, : self.n_atoms] = np.maximum(codes, 0).mean(axis=1)
            out[a : a + 2048, self.n_atoms :] = np.maximum(-codes, 0).mean(axis=1)
        return out

    def reconstruct(self, X: ArrayLike) -> FloatArray:
        """Windows rebuilt from their sparse codes (overlapping patches averaged), in the original units."""
        Z = self._standardise(X)
        P = self.patch_length
        codes = self._codes(Z)
        patches = (codes @ self.dictionary_.components_).reshape(Z.shape[0], codes.shape[1], self.n_channels_, P)
        out, hits = np.zeros_like(Z), np.zeros(Z.shape[2])
        for k, s in enumerate(self._starts(Z.shape[2])):
            out[:, :, s : s + P] += patches[:, k]
            hits[s : s + P] += 1
        rebuilt: FloatArray = out / hits * self.scale_ + self.mean_  # every sample is covered
        return rebuilt

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> StrArray:
        """``atom<k>__pos`` for every atom, then ``atom<k>__neg``."""
        names = [f"atom{k:02d}__pos" for k in range(self.n_atoms)]
        names += [f"atom{k:02d}__neg" for k in range(self.n_atoms)]
        return np.asarray(names, dtype=str)
