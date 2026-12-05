"""Representations learned once per outer fold, then shared by every classifier evaluated on those folds.

A learned representation (a sparse-coding dictionary, an autoencoder) is part of the model. For outer fold *k*
it may only see fold *k*'s training subjects, and it is only valid for those folds::

    folds = hd.Folds.make(windows, "kfold-5")
    sc = hd.fit_features(windows, SparseCodingFeatures(fs=windows.fs), folds)  # fold k: training subjects of k
    a = hd.fit_evaluate(windows, LogisticRegression(), features=sc)  # uses sc's folds
    b = hd.fit_evaluate(windows, RandomForestClassifier(), features=sc)  # no refitting of the dictionary

``fit_evaluate`` refuses learned features on other folds or other windows, so a representation can never be
evaluated on subjects it was fitted on.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Protocol, cast

import numpy as np
import sklearn
from joblib import Parallel, delayed
from sklearn.base import clone

from har_datasets.core.cache import Cache, derive
from har_datasets.core.component import Component
from har_datasets.core.persistence import read_manifest
from har_datasets.core.types import FloatArray, Split
from har_datasets.core.windows import Windows
from har_datasets.evaluation.splits import Folds
from har_datasets.logging import logger


class Transformer(Protocol):
    """What a feature extractor offers: ``fit(X, y)`` and ``transform(X)`` on ``(n, channels, time)`` windows."""

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> object: ...  # noqa: D102

    def transform(self, X: np.ndarray) -> np.ndarray: ...  # noqa: D102


def _signature(windows: Windows) -> str:
    """Identity of a window set: its flow fingerprint, else a digest of its shape, labels and subjects."""
    if windows.fingerprint is not None:
        return windows.fingerprint
    h = hashlib.sha256(repr(windows.X.shape).encode())
    for a in (windows.y, windows.subjects):
        h.update("\x1f".join(map(str, a.tolist())).encode())
    return "unfingerprinted:" + h.hexdigest()[:16]


def _spec(extractor: object) -> str | None:
    try:
        return Component.from_object(extractor).model_dump_json()
    except TypeError:
        return None


@dataclass(eq=False)
class FoldFeatures:
    """One fitted feature extractor per outer fold, each fitted on that fold's training windows only.

    Made by :func:`fit_features`; pass it as ``features=`` to :func:`~har_datasets.evaluation.fit_evaluate`.

    Attributes:
        folds: The folds the extractors belong to.
        extractors: Fold number -> extractor fitted on that fold's training subjects.
        train_subjects: Fold number -> the subjects its extractor saw.
        names: Output feature names.
        signature: Identity of the windows they were fitted for.
        n_windows: Number of those windows.
        key: Provenance of the features (data + extractor spec) for the model cache, or None.
        fit_seconds: Fold number -> fit time (0 when loaded).
        from_cache: Folds whose fitted extractor was loaded from the cache.
        extra: Columns appended to every fold's features (stateless features, see :meth:`with_columns`).
    """

    folds: Folds
    extractors: Mapping[int, Transformer]
    train_subjects: Mapping[int, list[str]]
    names: list[str]
    signature: str
    n_windows: int
    key: str | None = None
    fit_seconds: Mapping[int, float] = field(default_factory=dict)
    from_cache: tuple[int, ...] = ()
    extra: FloatArray | None = field(default=None, repr=False)
    _memo: dict[int, FloatArray] = field(default_factory=dict, repr=False)

    def __repr__(self) -> str:
        some = next(iter(self.extractors.values()))
        return (
            f"FoldFeatures({type(some).__name__}, {self.folds.strategy}, folds={len(self.extractors)}, "
            f"features={len(self.names)})"
        )

    def extractor(self, fold: int) -> Transformer:
        """The extractor fitted for ``fold`` (fitted on its training subjects only)."""
        return self.extractors[fold]

    def check(self, windows: Windows, folds: Folds | None = None) -> None:
        """Raise unless these features were fitted on ``windows`` (and on ``folds``, if given).

        Raises:
            ValueError: Different windows, or different folds: some test subject could have been seen in fitting.
        """
        if _signature(windows) != self.signature:
            raise ValueError(f"These features were fitted on other windows than {windows!r}")
        if folds is not None and folds.test != self.folds.test:
            raise ValueError(
                "These features were learned on different folds: some test subjects of the requested folds were "
                "training subjects of the representation. Evaluate on the same folds (leave strategy= unset, or "
                "pass their .folds), or fit_features again for the new folds."
            )

    def matrix(self, fold: int, windows: Windows) -> FloatArray:
        """Features of every window (training and test) from fold ``fold``'s extractor (computed once)."""
        self.check(windows)
        if fold not in self._memo:
            F = np.asarray(self.extractors[fold].transform(windows.X), dtype=np.float64)
            self._memo[fold] = F if self.extra is None else np.hstack([F, self.extra])
        return self._memo[fold]

    def with_columns(self, F: FloatArray, names: Sequence[str]) -> FoldFeatures:
        """These features plus the same precomputed (stateless, unfitted) columns on every fold.

        For example hand-crafted features alongside the learned ones:
        ``sc.with_columns(*compute_features(windows, "hand_crafted"))``.

        Raises:
            ValueError: If ``F`` does not have one row per window.
        """
        if len(F) != self.n_windows or len(names) != np.shape(F)[1]:
            raise ValueError(f"Need a ({self.n_windows}, {len(names)}) matrix, got {np.shape(F)}")
        extra = F if self.extra is None else np.hstack([self.extra, F])
        digest = hashlib.sha256(np.ascontiguousarray(F, dtype=np.float64).tobytes()).hexdigest()
        key = None if self.key is None else derive(self.key, f"with_columns|{digest}")
        return replace(self, names=[*self.names, *names], key=key, extra=np.asarray(extra, np.float64), _memo={})


def _fit_one(
    extractor: object, windows: Windows, fold: int, split: Split, cache: Cache | None, spec: str | None
) -> tuple[int, Transformer, list[str], float, bool]:
    train, _ = split
    subjects = sorted(np.unique(windows.subjects[train]).tolist())
    key = None
    if cache is not None and cache.models and spec is not None and windows.fingerprint is not None:
        payload = json.dumps({"extractor": spec, "train_subjects": subjects, "sklearn": sklearn.__version__})
        key = derive(windows.fingerprint, f"features-fit|{payload}")
        if (stored := cache.get_model(key)) is not None:
            meta = read_manifest(cache.model_path(key)).get("meta")
            seconds = meta.get("fit_seconds") if isinstance(meta, dict) else None
            logger.info("fold {}: fitted {} loaded from the cache", fold, type(stored).__name__)
            return (
                fold,
                cast("Transformer", stored),
                subjects,
                float(seconds) if isinstance(seconds, int | float) else 0.0,
                True,
            )
    est = cast("Transformer", clone(extractor))
    t0 = time.perf_counter()
    est.fit(windows.X[train], windows.y[train])
    seconds = time.perf_counter() - t0
    logger.info("fold {}: fitted {} on {} training windows in {:.1f}s", fold, type(est).__name__, len(train), seconds)
    if key is not None and cache is not None:
        cache.put_model(key, est, meta={"dataset": windows.dataset, "fold": fold, "train_subjects": list(subjects),
                                        "fit_seconds": seconds, "kind": "features"})  # fmt: skip
    return fold, est, subjects, seconds, False


def fit_features(
    windows: Windows,
    extractor: object,
    strategy: str | Folds = "loso",
    *,
    cache: Cache | None = None,
    n_jobs: int | None = None,
) -> FoldFeatures:
    """Fit a learned feature extractor once per outer fold, on that fold's training windows only.

    Args:
        windows: The windows (the extractor sees ``windows.X``; labels are passed too, for supervised extractors).
        extractor: An unfitted scikit-learn style transformer on ``(n, channels, time)`` windows, e.g.
            :class:`~har_datasets.features.SparseCodingFeatures` or
            ``har_datasets.models.deep.ConvAutoencoderFeatures``. It is cloned per fold.
        strategy: The outer folds (a :class:`~har_datasets.evaluation.splits.Folds` or a strategy name).
        cache: With ``Cache(models=True)``, fitted extractors are stored (keyed by windows, extractor and training
            subjects) and loaded by later calls on the same folds.
        n_jobs: Folds fitted in parallel (joblib semantics).

    Returns:
        The per-fold fitted extractors, ready for ``fit_evaluate(..., features=...)``.
    """
    folds = Folds.make(windows, strategy) if isinstance(strategy, str) else strategy
    spec = _spec(extractor)
    fitted = Parallel(n_jobs=n_jobs)(
        delayed(_fit_one)(extractor, windows, i, s, cache, spec) for i, s in folds.indexed_splits(windows)
    )
    first = fitted[0][1]
    names = [str(n) for n in first.get_feature_names_out()] if hasattr(first, "get_feature_names_out") else []
    if not names:
        names = [f"f{k}" for k in range(np.asarray(first.transform(windows.X[:1])).shape[1])]
    fp = windows.fingerprint
    return FoldFeatures(
        folds=folds,
        extractors={f: e for f, e, *_ in fitted},
        train_subjects={f: s for f, _, s, *_ in fitted},
        names=names,
        signature=_signature(windows),
        n_windows=len(windows),
        key=None if fp is None or spec is None else derive(fp, f"fold-features|{spec}"),
        fit_seconds={f: t for f, _, _, t, _ in fitted},
        from_cache=tuple(f for f, *_, loaded in fitted if loaded),
    )
