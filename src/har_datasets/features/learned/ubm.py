"""A universal background model (UBM): a Gaussian mixture over window features, fitted without labels.

The idea comes from speaker verification (Reynolds, Quatieri & Dunn, 2000, *Speaker verification using adapted
Gaussian mixture models*). A large Gaussian mixture is fitted by EM, without labels, to short frames of speech from
many speakers: the universal background model. A speaker is then **registered** ("enrolled") by one MAP step from
it: each component's mean moves towards the speaker's frames in proportion to how many of them the component
explains, and components the speaker never visits stay where they were. Here the weights move too (they carry much of
the difference between activities); the variances stay the UBM's.

Here the speakers are activities, and the frames are windows (or short frames inside each window) described by a
feature set. The UBM can be fitted on far more unlabelled data than any one dataset has labelled: a
:class:`~har_datasets.flows.Pool` of many datasets, through :func:`~har_datasets.evaluation.fit_features` with
``pretrain=``. :class:`UBMFeatures` turns windows into what the classes are registered with:

* ``output="statistics"``: each window's Baum-Welch statistics against the UBM (per component *k*, the occupancy
  ``N_k = Σ_t γ_tk`` and the first-order statistic ``F_k = Σ_t γ_tk (z_t − μ_k) / σ_k`` over the window's frames
  *t*, with ``γ_tk`` the UBM's posterior of component *k* for frame *t*), for
  :class:`~har_datasets.models.MAPClassifier`, which registers every class by one MAP step and scores windows
  against each;
* ``output="supervector"``: the UBM registered to each window by its own MAP step: its adapted weights and its
  adapted means relative to the UBM's (``√w_k F_k / (N_k + r)``, the GMM supervector of speaker recognition), a
  fixed-length representation for any classifier;
* ``output="posteriors"``: each window's mean posterior (responsibility) of every component, ``N_k / T`` over its
  ``T`` frames;
* ``output="log_likelihood"``: each window's mean of ``log w_k + log N(z_t; μ_k, Σ_k)`` over its frames, per
  component (their softmax is the posteriors, their log-sum-exp the frame's log-likelihood).

Several can be combined (``output=("supervector", "log_likelihood")``): their columns are concatenated. The UBM's
covariances are diagonal by default (``covariance_type``: also ``"full"``, ``"tied"`` or ``"spherical"``); the
statistics are taken in each component's whitened coordinates, so registration and scoring are the same for all.

The same MAP step, without labels, makes a narrower background model from the universal one:
:meth:`UBMFeatures.specialise` registers the UBM to, say, every window recorded at one body site, and the classes are
then registered from that. A UBM fitted on accelerometers at every site is a profile of movement in general; each
site's model is that profile adapted to the site.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from typing import Literal, Self

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.utils import Tags
from sklearn.utils.validation import check_is_fitted

from har_datasets.core.types import FloatArray, IntArray, StrArray
from har_datasets.features.base import check_windows
from har_datasets.features.spec import FeatureSet, make_features

#: windows transformed at a time (bounds the feature union's temporaries)
_CHUNK = 20_000
#: what :class:`UBMFeatures` can give for each window (see the module documentation)
type Output = Literal["statistics", "supervector", "posteriors", "log_likelihood"]
OUTPUTS: tuple[str, ...] = ("statistics", "supervector", "posteriors", "log_likelihood")
#: standardised features are clipped at this many standard deviations before the projection
_CLIP = 8.0
#: posteriors below this count as 0: they are noise, and columns of near-zero values that are not quite constant
#: upset scalers downstream (in float32, dividing by their tiny spread overflows)
_FLOOR = 1e-10


def _factor(gmm: GaussianMixture, k: int) -> FloatArray:
    """Component ``k``'s precision Cholesky factor ``L_k``, with ``Σ_k⁻¹ = L_k L_kᵀ``.

    A matrix (full, tied), or the vector or number that multiplies elementwise (diagonal, spherical).
    """
    L = np.asarray(gmm.precisions_cholesky_)
    out: FloatArray = L if gmm.covariance_type == "tied" else L[k]
    return out


def _whiten(gmm: GaussianMixture, V: FloatArray, k: int) -> FloatArray:
    """Rows of ``V`` (offsets from component ``k``'s mean, or sums of them) in its whitened coordinates."""
    L = _factor(gmm, k)
    out: FloatArray = V @ L if L.ndim == 2 else V * L
    return out


def component_log_likelihoods(gmm: GaussianMixture, Z: ArrayLike) -> FloatArray:
    """``log w_k + log N(z; μ_k, Σ_k)`` for every frame and component, ``(n_frames, K)``.

    Their softmax over *k* is the posteriors (responsibilities) and their log-sum-exp the frame's log-likelihood.
    Any covariance type.
    """
    frames = np.asarray(Z, dtype=np.float64)
    k, d = gmm.means_.shape
    out = np.empty((len(frames), k))
    for c in range(k):
        Lc = _factor(gmm, c)
        log_det = np.log(np.diag(Lc)).sum() if Lc.ndim == 2 else (np.log(Lc).sum() if Lc.ndim == 1 else d * np.log(Lc))
        u = _whiten(gmm, frames - gmm.means_[c], c)
        out[:, c] = np.log(gmm.weights_[c]) + log_det - 0.5 * (d * np.log(2 * np.pi) + (u**2).sum(axis=1))
    return out


def even_shares(counts: ArrayLike, budget: int) -> IntArray:
    """Split ``budget`` draws as evenly as possible over groups of ``counts`` items, none taking more than it has.

    Example:
        >>> even_shares([1000, 10, 500], 300).tolist()
        [145, 10, 145]
    """
    sizes = np.asarray(counts, dtype=np.intp)
    shares = np.zeros_like(sizes)
    remaining, left = int(budget), len(sizes)
    for i in np.argsort(sizes, kind="stable"):
        shares[i] = min(int(sizes[i]), remaining // left)
        remaining -= int(shares[i])
        left -= 1
    return shares


def ubm_statistics(gmm: GaussianMixture, Z: ArrayLike, frames_per_window: int = 1) -> tuple[FloatArray, FloatArray]:
    """Baum-Welch statistics of windows against a Gaussian mixture (any covariance type).

    Args:
        gmm: A fitted ``GaussianMixture``: the UBM.
        Z: Frames ``(n_windows * frames_per_window, dims)``, each window's frames together and in order.
        frames_per_window: Frames per window.

    Returns:
        ``(N, F)``: the occupancies ``N[i, k] = Σ_t γ_tk`` shaped ``(n_windows, K)``, and the first-order statistics
        ``F[i, k] = Σ_t γ_tk L_kᵀ (z_t − μ_k)`` shaped ``(n_windows, K, dims)``, sums over window *i*'s frames *t*.
        ``L_k`` whitens component *k* (``Σ_k⁻¹ = L_k L_kᵀ``), so ``F`` is in units of its spread: for diagonal
        covariances, ``(z_t − μ_k) / σ_k``. Posteriors below ``1e-10`` count as 0.

    Raises:
        ValueError: If ``Z`` does not hold whole windows.
    """
    frames = np.asarray(Z, dtype=np.float64)
    if len(frames) % frames_per_window:
        raise ValueError(f"{len(frames)} frames are not whole windows of {frames_per_window}")
    n, (k, d) = len(frames) // frames_per_window, gmm.means_.shape
    posteriors = gmm.predict_proba(frames)
    posteriors = np.where(posteriors < _FLOOR, 0.0, posteriors).reshape(n, frames_per_window, k)
    N = posteriors.sum(axis=1)
    first = np.einsum("nmk,nmd->nkd", posteriors, frames.reshape(n, frames_per_window, d))
    residual = first - N[..., None] * gmm.means_[None]
    if gmm.covariance_type == "diag":
        F = residual * np.asarray(gmm.precisions_cholesky_)[None]
    else:
        F = np.stack([_whiten(gmm, residual[:, c], c) for c in range(k)], axis=1)
    return N, F


class UBMFeatures(TransformerMixin, BaseEstimator):  # type: ignore[misc]
    """A universal background model over a feature set, and each window's statistics (or supervector) against it.

    Fitting describes every window (or every frame of ``frame`` seconds inside it) with the feature set, puts the
    features on one scale (non-finite values to the median, standardised, clipped at ±8 standard deviations),
    projects them onto their ``dims`` main components (PCA) and fits a ``n_components`` Gaussian mixture by EM (diagonal
    covariances by default): the UBM. No labels are used, so it can be fitted on a pool of many datasets
    (:func:`~har_datasets.evaluation.fit_features` with ``pretrain=``).

    Args:
        features: The feature set describing each frame: a preset name or a :class:`~har_datasets.features.FeatureSet`.
        n_components: Components of the mixture.
        dims: Dimensions kept by the projection.
        fs: Sampling rate of the windows in Hz.
        frame: Frame length in seconds; None makes the whole window one frame.
        hop: Frame step in seconds (default: half a frame).
        output: ``"statistics"`` (for :class:`~har_datasets.models.MAPClassifier`), ``"supervector"``,
            ``"posteriors"`` or ``"log_likelihood"``, or several of them in a tuple (see the module documentation).
        covariance_type: The mixture's covariances: ``"diag"``, ``"full"``, ``"tied"`` or ``"spherical"``.
        relevance: The relevance factor *r* of each window's own MAP step (``output="supervector"`` only).
        max_frames: Frames sampled from the fitting windows (whole windows at a time) to fit the projection and UBM;
            None uses them all. See :meth:`fit` for spreading the sample over groups.
        max_iter: EM iterations.
        random_state: Seed for the sampling, the projection and EM.
        channel_names: Channel names, for the feature set.

    Attributes:
        gmm_: The UBM (``sklearn.mixture.GaussianMixture``) in the projected space.
        pca_: The projection.
        frames_per_window_: Frames per window.
    """

    def __init__(
        self,
        features: str | FeatureSet = "hand_crafted",
        n_components: int = 16,
        dims: int = 24,
        *,
        fs: float,
        frame: float | None = None,
        hop: float | None = None,
        output: Output | tuple[Output, ...] = "statistics",
        covariance_type: Literal["diag", "full", "tied", "spherical"] = "diag",
        relevance: float = 4.0,
        max_frames: int | None = 200_000,
        max_iter: int = 200,
        random_state: int = 0,
        channel_names: Sequence[str] | None = None,
    ) -> None:
        self.features = features
        self.n_components = n_components
        self.dims = dims
        self.fs = fs
        self.frame = frame
        self.hop = hop
        self.output = output
        self.covariance_type = covariance_type
        self.relevance = relevance
        self.max_frames = max_frames
        self.max_iter = max_iter
        self.random_state = random_state
        self.channel_names = channel_names

    def __sklearn_tags__(self) -> Tags:
        """Declare that 3D input is accepted."""
        tags: Tags = super().__sklearn_tags__()
        tags.input_tags.three_d_array = True
        return tags

    def _frame_geometry(self, n_timesteps: int) -> tuple[int, int, int]:
        """``(length, hop, frames per window)`` in samples.

        Raises:
            ValueError: If a frame is longer than the windows.
        """
        if self.frame is None:
            return n_timesteps, n_timesteps, 1
        length = max(2, round(self.frame * self.fs))
        hop = max(1, round(self.hop * self.fs)) if self.hop is not None else max(1, length // 2)
        if length > n_timesteps:
            raise ValueError(f"Frames of {length} samples do not fit in windows of {n_timesteps}")
        return length, hop, (n_timesteps - length) // hop + 1

    def _frames(self, X: np.ndarray) -> np.ndarray:
        """Every window's frames, ``(n_windows * frames_per_window, channels, length)``, each window's together."""
        length, hop, _ = self._frame_geometry(X.shape[2])
        if self.frame is None:
            return X
        f = sliding_window_view(X, length, axis=2)[:, :, ::hop]
        return np.ascontiguousarray(f.transpose(0, 2, 1, 3).reshape(-1, X.shape[1], length))

    def _described(self, X: np.ndarray) -> np.ndarray:
        """The feature set on every frame, put on one scale: ``(n_frames, n_features)``."""
        parts = [np.asarray(self.extractor_.transform(self._frames(X[i : i + _CHUNK])), dtype=np.float64)
                 for i in range(0, len(X), _CHUNK)]  # fmt: skip
        F = np.concatenate(parts) if parts else np.empty((0, len(self.median_)))
        F = np.where(np.isfinite(F), F, self.median_)
        return np.clip((F - self.mean_) / self.scale_, -_CLIP, _CLIP)

    def fit(self, X: ArrayLike, y: ArrayLike | None = None, groups: ArrayLike | None = None) -> Self:
        """Fit the projection and the UBM to the windows (labels are ignored).

        Up to ``max_frames`` frames are used, drawn at random (whole windows; seeded by ``random_state``). With
        ``groups`` (a site, dataset or subject per window), the draw is spread evenly over the groups instead: each
        gets an equal share, or all its windows if it has fewer, so a few large groups do not make up the whole
        sample.

        Raises:
            ValueError: For a frame longer than the windows, an unknown ``output``, or ``groups`` of another length.
        """
        unknown = [o for o in self._outputs() if o not in OUTPUTS]
        if unknown or not self._outputs():
            raise ValueError(f"output must be one or more of {OUTPUTS}, not {self.output!r}")
        arr = check_windows(X)
        self.n_features_in_, self.n_timesteps_ = int(arr.shape[1]), int(arr.shape[2])
        self.frames_per_window_ = self._frame_geometry(self.n_timesteps_)[2]
        rng = np.random.default_rng(self.random_state)
        budget = len(arr) if self.max_frames is None else max(1, self.max_frames // self.frames_per_window_)
        if groups is not None:
            labels = np.asarray(groups)
            if len(labels) != len(arr):
                raise ValueError(f"groups has {len(labels)} entries for {len(arr)} windows")
            _, inverse = np.unique(labels, return_inverse=True)
            shares = even_shares(np.bincount(inverse), budget)
            pick = np.concatenate([rng.choice(np.flatnonzero(inverse == g), s, replace=False)
                                   for g, s in enumerate(shares)])  # fmt: skip
            sample = arr[np.sort(pick)]
        elif budget < len(arr):
            sample = arr[np.sort(rng.choice(len(arr), budget, replace=False))]
        else:
            sample = arr
        frames = self._frames(sample)
        self.extractor_ = make_features(self.features, fs=self.fs, channel_names=self.channel_names).fit(frames[:1])
        raw = np.concatenate([np.asarray(self.extractor_.transform(frames[i : i + _CHUNK]), dtype=np.float64)
                              for i in range(0, len(frames), _CHUNK)])  # fmt: skip
        finite = np.where(np.isfinite(raw), raw, np.nan)
        with np.errstate(all="ignore"):
            self.median_ = np.nan_to_num(np.nanmedian(finite, axis=0))
            filled = np.where(np.isfinite(raw), raw, self.median_)
            self.mean_ = filled.mean(axis=0)
            scale = filled.std(axis=0)
        self.scale_ = np.where(scale > 0, scale, 1.0)
        scaled = np.clip((filled - self.mean_) / self.scale_, -_CLIP, _CLIP)
        dims = min(self.dims, scaled.shape[1], len(scaled))
        self.pca_ = PCA(dims, random_state=self.random_state).fit(scaled)
        self.gmm_ = GaussianMixture(
            self.n_components, covariance_type=self.covariance_type, reg_covar=1e-3, max_iter=self.max_iter,
            random_state=self.random_state,
        ).fit(self.pca_.transform(scaled))  # fmt: skip
        return self

    def project(self, X: ArrayLike) -> FloatArray:
        """Every frame of every window in the UBM's space: ``(n_windows * frames_per_window_, dims)``."""
        check_is_fitted(self)
        arr = check_windows(X)
        if arr.shape[1:] != (self.n_features_in_, self.n_timesteps_):
            raise ValueError(
                f"X has windows of shape {arr.shape[1:]}, but {type(self).__name__} was fitted on "
                f"{(self.n_features_in_, self.n_timesteps_)} (channels, time)"
            )
        out: FloatArray = self.pca_.transform(self._described(arr))
        return out

    def statistics(self, X: ArrayLike) -> tuple[FloatArray, FloatArray]:
        """Each window's ``(N, F)`` against the UBM (see :func:`ubm_statistics`)."""
        return ubm_statistics(self.gmm_, self.project(X), self.frames_per_window_)

    def specialise(self, X: ArrayLike, relevance: float = 16.0, *, adapt_weights: bool = True, n_iter: int = 1) -> Self:
        """A copy whose UBM is registered to the windows ``X`` by MAP-EM, without labels.

        This makes a background model for a narrower population (one body site, one device, one group of people)
        from the universal one, the way :class:`~har_datasets.models.MAPClassifier` registers each class. One step
        (the default, as in speaker verification): with the UBM's posteriors ``γ_tk`` of the frames ``z_t`` of ``X``,
        ``N_k = Σ_t γ_tk``, every component moves towards the frames it explains by ``α_k = N_k / (N_k + r)``:

        * its mean to ``(Σ_t γ_tk z_t + r μ_k) / (N_k + r)``, with the UBM's mean ``μ_k`` as the prior;
        * its weight to ``α_k N_k / T + (1 − α_k) w_k``, renormalised (``T`` frames).

        More steps (``n_iter``) recompute the posteriors under the adapted model and update again, the UBM staying
        the prior. Covariances, the projection and the feature scaling stay as they are, so the statistics of the
        copy and the original have the same layout (``dims``, ``n_components``).

        Args:
            X: The windows of the narrower population (labels are not used).
            relevance: The relevance factor *r*: how many frames it takes to move a component halfway.
            adapt_weights: Adapt the components' weights as well as their means.
            n_iter: MAP-EM steps.
        """
        Z = self.project(X)
        prior = self.gmm_
        out = copy.deepcopy(self)
        for _ in range(n_iter):
            posteriors = out.gmm_.predict_proba(Z)
            posteriors = np.where(posteriors < _FLOOR, 0.0, posteriors)
            n = posteriors.sum(axis=0)
            out.gmm_.means_ = (posteriors.T @ Z + relevance * prior.means_) / (n + relevance)[:, None]
            if adapt_weights:
                alpha = n / (n + relevance)
                weights = alpha * n / n.sum() + (1 - alpha) * prior.weights_
                out.gmm_.weights_ = weights / weights.sum()
        return out

    def _outputs(self) -> tuple[str, ...]:
        return (self.output,) if isinstance(self.output, str) else tuple(self.output)

    def transform(self, X: ArrayLike) -> FloatArray:
        """The columns of every ``output``, concatenated.

        Per window:

        * ``"statistics"``: ``[N, F]``, ``K + K·dims`` columns;
        * ``"supervector"``: ``[ŵ, √w·δ]``, ``K + K·dims`` columns: the window's own MAP step from the UBM (relevance
          ``relevance``), its adapted weights ``ŵ_k = α_k N_k / T + (1 − α_k) w_k`` (``T`` frames,
          ``α_k = N_k / (N_k + r)``) and its adapted means' offsets from the UBM's,
          ``δ_k = F_k / (N_k + r)`` (whitened), scaled by ``√w_k``;
        * ``"posteriors"``: ``N / T``, ``K`` columns;
        * ``"log_likelihood"``: the frames' mean ``log w_k + log N(z; μ_k, Σ_k)``, ``K`` columns.
        """
        outputs = self._outputs()
        Z = self.project(X)
        T = self.frames_per_window_
        parts: list[FloatArray] = []
        N, F = ubm_statistics(self.gmm_, Z, T) if set(outputs) - {"log_likelihood"} else (None, None)
        for output in outputs:
            if output == "log_likelihood":
                parts.append(component_log_likelihoods(self.gmm_, Z).reshape(-1, T, self.n_components).mean(axis=1))
                continue
            assert N is not None and F is not None
            if output == "statistics":
                parts += [N, F.reshape(len(F), -1)]
            elif output == "posteriors":
                parts.append(N / T)
            else:
                w = self.gmm_.weights_
                alpha = N / (N + self.relevance)
                weights = alpha * N / T + (1 - alpha) * w[None]
                means = F / (N + self.relevance)[..., None] * np.sqrt(w)[None, :, None]
                parts += [weights / weights.sum(axis=1, keepdims=True), means.reshape(len(F), -1)]
        return np.concatenate(parts, axis=1)

    def score_samples(self, X: ArrayLike) -> FloatArray:
        """The mean log-likelihood of each window's frames under the UBM (higher: the UBM knows the window better)."""
        out: FloatArray = self.gmm_.score_samples(self.project(X)).reshape(-1, self.frames_per_window_).mean(axis=1)
        return out

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> StrArray:
        """Column names, per output.

        ``n00`` ..., ``f00_00`` ... (statistics); ``w00`` ..., ``m00_00`` ... (supervector); ``p00`` ...
        (posteriors); ``ll00`` ... (log_likelihood).
        """
        check_is_fitted(self)
        k, d = self.gmm_.means_.shape
        pairs = [f"{c:02d}_{j:02d}" for c in range(k) for j in range(d)]
        names: list[str] = []
        for output in self._outputs():
            first, second = {"statistics": ("n", "f"), "supervector": ("w", "m"), "posteriors": ("p", None),
                             "log_likelihood": ("ll", None)}[output]  # fmt: skip
            names += [f"{first}{c:02d}" for c in range(k)] + ([f"{second}{p}" for p in pairs] if second else [])
        return np.asarray(names, dtype=str)


__all__ = ["OUTPUTS", "UBMFeatures", "component_log_likelihoods", "even_shares", "ubm_statistics"]
