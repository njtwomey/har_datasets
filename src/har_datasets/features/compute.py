"""Compute (and cache) feature matrices for whole sets of windows.

The extractors in this package are stateless per window (fitting only records shapes), so features can be
computed once for every window and reused across cross-validation folds and classifiers without leakage.
The cache key extends the windows' provenance chain with the feature spec's JSON. Matrices are float32, computed
or cached alike, so a warm run gives exactly the numbers of a cold one.

Multi-scale windows (from a :class:`~har_datasets.flows.Ticker`) get features per time scale, side by side,
with columns prefixed by the scale (``"20s/chest.acc.x__mean"``); each scale is cached on its own.

**In parallel.** The windows are cut into batches whose size depends only on the window shape, and batches are
computed at once (``n_jobs``), so the result never depends on ``n_jobs`` and ``n_jobs`` is not part of any key.
Extractors whose work is vectorised numpy (most of them: numpy releases the GIL in its loops) run in threads, which
share the windows and the output without copying them and start at once; the native thread pools (BLAS, OpenMP) are
limited to one thread each meanwhile, so the threads do not oversubscribe the cores. Extractors that hold the GIL
while they compute (:attr:`~har_datasets.features.base.WindowFeatures.holds_gil`: SciPy's peak search, EMD's
sifting in Python) run in processes instead, with the windows memory-mapped rather than copied to each worker. By
default every core is used, except inside a joblib worker (a fold run in parallel, say), where the enclosing level
already uses them and batches are computed one after another. Parameters that only say how to compute (an
extractor's own ``n_jobs``, listed in its :attr:`~har_datasets.features.base.WindowFeatures.execution_params`)
are left out of keys too.

**In memory.** Without a :class:`~har_datasets.core.cache.Cache`, fingerprinted windows still have their features
kept, in a process-wide store bounded by size (:data:`feature_memory`, least recently used first), so repeated
evaluations of the same windows compute them once. Windows without a fingerprint (made by ad-hoc code) are never kept.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Mapping

import numpy as np
from joblib import Parallel, delayed
from sklearn.pipeline import FeatureUnion, Pipeline
from threadpoolctl import threadpool_limits  # type: ignore[import-untyped]

from har_datasets.core.cache import Cache
from har_datasets.core.component import REF, Component, import_target, is_reference, source_hash
from har_datasets.core.fingerprint import derive
from har_datasets.core.types import Float32Array
from har_datasets.core.windows import Windows
from har_datasets.features.base import WindowFeatures, workers
from har_datasets.features.spec import FeatureSet, preset
from har_datasets.features.taper import Taper
from har_datasets.logging import logger, timed

type Features = tuple[Float32Array, list[str]]

#: default size of :data:`feature_memory`
DEFAULT_MEMORY_BYTES = 2 * 2**30


class FeatureMemory:
    """A process-wide store of feature matrices in memory, bounded by their size; the least recently used go first.

    :func:`compute_features` keeps what it computes here when it is given no cache and the windows have a fingerprint,
    so evaluating several models on the same windows computes the features once. The matrices are float32 and
    read-only, as cache hits are. It is safe to use from several threads.

    Args:
        max_bytes: Most bytes held (0 turns the store off). A matrix larger than this is never held.

    Attributes:
        hits: Lookups that found a matrix.
        misses: Lookups that did not.

    Example:
        >>> from har_datasets.features import feature_memory
        >>> feature_memory.max_bytes = 512 * 2**20  # hold at most 512 MiB of features
        >>> feature_memory.max_bytes = DEFAULT_MEMORY_BYTES
    """

    def __init__(self, max_bytes: int = DEFAULT_MEMORY_BYTES) -> None:
        self._max_bytes = max_bytes
        self.hits = 0
        self.misses = 0
        self._entries: OrderedDict[str, Features] = OrderedDict()
        self._lock = threading.Lock()

    def __repr__(self) -> str:
        return (
            f"FeatureMemory(entries={len(self)}, mb={self.nbytes / 2**20:.0f}, max_mb={self.max_bytes / 2**20:.0f}, "
            f"hits={self.hits}, misses={self.misses})"
        )

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: object) -> bool:
        return key in self._entries

    @property
    def nbytes(self) -> int:
        """Bytes held."""
        with self._lock:
            return sum(F.nbytes for F, _ in self._entries.values())

    @property
    def max_bytes(self) -> int:
        """Most bytes held; setting it evicts the least recently used matrices beyond it."""
        return self._max_bytes

    @max_bytes.setter
    def max_bytes(self, value: int) -> None:
        if value < 0:
            raise ValueError(f"max_bytes must be at least 0, got {value}")
        with self._lock:
            self._max_bytes = value
            self._evict()

    def get(self, key: str) -> Features | None:
        """The matrix and feature names stored under ``key``, or None."""
        with self._lock:
            value = self._entries.get(key)
            if value is None:
                self.misses += 1
                return None
            self._entries.move_to_end(key)
            self.hits += 1
            return value[0], list(value[1])

    def put(self, key: str, F: np.ndarray, names: list[str]) -> Features:
        """Keep a matrix under ``key``.

        Returns:
            What later lookups return: the matrix as a read-only float32 array, and the names.
        """
        F32 = np.asarray(F, dtype=np.float32).view()
        F32.flags.writeable = False  # shared by every lookup: nobody may change it
        value: Features = (F32, list(names))
        with self._lock:
            if F32.nbytes <= self._max_bytes:
                self._entries[key] = value
                self._entries.move_to_end(key)
                self._evict()
        return F32, list(names)

    def clear(self) -> None:
        """Forget every matrix (and reset the counts)."""
        with self._lock:
            self._entries.clear()
            self.hits = self.misses = 0

    def _evict(self) -> None:
        total = sum(F.nbytes for F, _ in self._entries.values())
        while self._entries and total > self._max_bytes:
            _, (F, _) = self._entries.popitem(last=False)
            total -= F.nbytes


#: the process-wide store :func:`compute_features` uses when it is given no cache
feature_memory = FeatureMemory()


def is_stateless(transformer: object) -> bool:
    """True for this package's extractors and unions / pipelines made only of them."""
    if isinstance(transformer, WindowFeatures | Taper):
        return True
    if isinstance(transformer, FeatureUnion):
        return all(is_stateless(t) for _, t in transformer.transformer_list if t not in ("drop", "passthrough"))
    if isinstance(transformer, Pipeline):
        return all(is_stateless(t) for _, t in transformer.steps)
    return False


type Spec = str | FeatureSet | Component
#: one spec for every time scale, or a spec per scale (scales left out get no features)
type ScaleSpecs = Spec | Mapping[str, Spec]


def compute_features(
    windows: Windows, features: ScaleSpecs, cache: Cache | None = None, *, n_jobs: int | None = None
) -> Features:
    """Feature matrix for every window.

    Args:
        windows: The windows (fingerprinted windows from a :class:`~har_datasets.flows.Flow` are cacheable).
        features: A preset name, a :class:`FeatureSet`, or a component building a stateless transformer. For
            multi-scale windows, either one of those (applied to every scale) or a mapping from scale name to
            spec, e.g. ``{"1s": "hand_crafted", "20s": "statistical"}``.
        cache: Optional cache. Without one, fingerprinted windows have their features kept in
            :data:`feature_memory` (in memory, for this process).
        n_jobs: Batches of windows computed at once (joblib semantics: -1 for every core; None: every core). Inside a
            joblib worker it is always one (see :func:`~har_datasets.features.base.workers`). It changes how fast,
            never what: the result and its key do not depend on it.

    Returns:
        ``(F, names)`` with ``F`` of shape ``(n_windows, n_features)``, float32 (read-only when it was stored).

    Raises:
        ValueError: If a component builds something that is not stateless per window.
        KeyError: If a mapping names a scale the windows do not have, or a preset is unknown.
    """
    if windows.views or isinstance(features, Mapping):
        return _per_scale(windows, features, cache, n_jobs)
    spec = preset(features) if isinstance(features, str) else features
    key = derive(windows.fingerprint, key_spec(spec)) if windows.fingerprint else None
    if key is not None:
        hit = cache.get_features(key) if cache is not None else feature_memory.get(key)
        if hit is not None:
            logger.info("Features cached for {} ({} columns)", windows.dataset, hit[0].shape[1])
            return np.asarray(hit[0], dtype=np.float32), list(hit[1])
    names_in = list(windows.channel_names)
    if isinstance(spec, FeatureSet):
        transformer: object = spec.build(windows.fs, names_in)
    else:
        transformer = spec.build(fs=windows.fs, channel_names=names_in)
    if not is_stateless(transformer) or not isinstance(transformer, WindowFeatures | FeatureUnion | Pipeline):
        raise ValueError(f"{type(transformer).__name__} is not a stateless per-window feature extractor")
    with timed(f"Computing features for {len(windows)} windows of {windows.dataset}"):
        F, names = _transform_in_batches(transformer, windows.X, n_jobs)
    if key is not None:  # what a later hit returns: read-only float32
        F, names = cache.put_features(key, F, names) if cache is not None else feature_memory.put(key, F, names)
    return F, names


#: the parameter a cache key adds for a class defined in a notebook or script (``__main__``): its source code's hash
CODE = "__code__"


def key_spec(spec: FeatureSet | Component) -> FeatureSet | Component:
    """``spec`` as it enters cache keys: without its extractors' execution parameters (see ``execution_params``).

    A :class:`FeatureSet` leaves them out itself when fingerprinted; a component is rewritten, nested ones too. Code
    that can change without its import path changing is identified by its source too: every function or class
    given as a parameter (``{"ref": ...}`` gains a ``"code"`` hash), and every class defined in a notebook or script
    (``__main__``, which gains a ``"__code__"`` parameter). Editing either gives new keys.
    """
    if isinstance(spec, FeatureSet):
        return spec
    return spec.model_copy(update={"params": _without_execution_params(spec.target, spec.params)})


def _without_execution_params(target: str, params: Mapping[str, object]) -> dict[str, object]:
    try:
        cls = import_target(target)
    except (ImportError, AttributeError, ValueError, TypeError):
        cls = None
    dropped: frozenset[str] = getattr(cls, "execution_params", frozenset()) if isinstance(cls, type) else frozenset()
    out = {k: _strip_nested(v) for k, v in params.items() if k not in dropped}
    if cls is not None and target.startswith("__main__"):
        out[CODE] = source_hash(cls)
    return out


def _strip_nested(value: object) -> object:
    """Nested component specs without their execution parameters, and references with their code's hash.

    A nested component is ``{"class": ..., "params": ...}``; a reference (a function or class) is ``{"ref": ...}``.
    """
    if isinstance(value, Mapping):
        if is_reference(value):
            try:
                return {**value, "code": source_hash(import_target(str(value[REF])))}
            except (ImportError, AttributeError, ValueError, TypeError):
                return dict(value)
        if isinstance(value.get("class"), str) and isinstance(value.get("params", {}), Mapping):
            params = _without_execution_params(value["class"], value.get("params", {}))
            return {**value, "params": params} if params or "params" in value else dict(value)
        return {k: _strip_nested(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_strip_nested(v) for v in value]
    return value


#: input bytes (as float64) per batch: bounds the extractors' temporaries and the union's per-batch outputs, and
#: gives the workers several batches each
BATCH_BYTES = 4 * 2**20


def holds_gil(transformer: object) -> bool:
    """Whether any extractor of ``transformer`` (a union or pipeline of them) holds the GIL while it computes."""
    if isinstance(transformer, FeatureUnion):
        return any(holds_gil(t) for _, t in transformer.transformer_list)
    if isinstance(transformer, Pipeline):
        return any(holds_gil(t) for _, t in transformer.steps)
    return bool(getattr(transformer, "holds_gil", False))


def _transform_in_batches(
    transformer: WindowFeatures | FeatureUnion | Pipeline, X: np.ndarray, n_jobs: int | None = None
) -> Features:
    """Fit on one window (stateless extractors only record shapes), then fill a preallocated matrix batch by batch.

    A ``FeatureUnion`` keeps every member's output alive while it concatenates them, so transforming all windows at
    once needs twice the final matrix; batches keep that overhead to one batch per worker. Batches have the same
    bounds whatever ``n_jobs``, so the result does not depend on it.
    """
    transformer.fit(X[:1])
    names = [str(n) for n in transformer.get_feature_names_out()]
    F: Float32Array = np.empty((len(X), len(names)), dtype=np.float32)
    per_window = max(1, int(np.prod(X.shape[1:])) * 8)
    step = max(1, BATCH_BYTES // per_window)
    bounds = [(a, min(a + step, len(X))) for a in range(0, len(X), step)]
    jobs = workers(n_jobs, len(bounds))
    if jobs == 1:
        for a, b in bounds:
            F[a:b] = transformer.transform(X[a:b])
    elif holds_gil(transformer):  # processes; joblib memory-maps the windows for them
        parts = Parallel(n_jobs=jobs, prefer="processes")(delayed(_transform)(transformer, X[a:b]) for a, b in bounds)
        for (a, b), part in zip(bounds, parts, strict=True):
            F[a:b] = part
    else:  # threads, writing straight into F; native thread pools limited so they do not multiply
        with threadpool_limits(limits=1):
            Parallel(n_jobs=jobs, require="sharedmem")(delayed(_fill)(transformer, X, F, a, b) for a, b in bounds)
    return F, names


def _transform(transformer: WindowFeatures | FeatureUnion | Pipeline, X: np.ndarray) -> Float32Array:
    out: Float32Array = np.asarray(transformer.transform(X), dtype=np.float32)
    return out


def _fill(
    transformer: WindowFeatures | FeatureUnion | Pipeline, X: np.ndarray, F: Float32Array, a: int, b: int
) -> None:
    F[a:b] = transformer.transform(X[a:b])


def _per_scale(windows: Windows, features: ScaleSpecs, cache: Cache | None, n_jobs: int | None) -> Features:
    specs = dict(features) if isinstance(features, Mapping) else dict.fromkeys(windows.scales, features)
    unknown = sorted(set(specs) - set(windows.scales))
    if unknown:
        raise KeyError(f"No time scale(s) {unknown} in {windows!r}; available: {list(windows.scales)}")
    blocks, names = [], []
    for scale in windows.scales:
        if scale not in specs:
            continue
        F, cols = compute_features(windows.view(scale), specs[scale], cache, n_jobs=n_jobs)
        blocks.append(F)
        names += [f"{scale}/{c}" if scale else c for c in cols]
    if not blocks:
        raise ValueError("No time scale selected for features")
    return np.hstack(blocks), names
