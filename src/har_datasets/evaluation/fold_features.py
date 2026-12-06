"""Representations learned once per outer fold, then shared by every classifier evaluated on those folds.

A learned representation (a sparse-coding dictionary, an autoencoder) is part of the model. For outer fold *k*
it may only see fold *k*'s training subjects, and it is only valid for those folds::

    folds = hd.Folds.make(windows, "kfold-5")
    sc = hd.fit_features(windows, SparseCodingFeatures(fs=windows.fs), folds)  # fold k: training subjects of k
    a = hd.fit_evaluate(windows, LogisticRegression(), features=sc)  # uses sc's folds
    b = hd.fit_evaluate(windows, RandomForestClassifier(), features=sc)  # no refitting of the dictionary

``fit_evaluate`` refuses learned features on other folds or other windows, so a representation can never be
evaluated on subjects it was fitted on.

Two variations:

* **Per time scale** (multi-scale windows): pass ``{"1s": SparseCodingFeatures(...), "20s": ...}``; each scale's
  extractor is fitted on that scale, and the features are put side by side (columns ``"<scale>/<name>"``).
* **Pre-training on more data**: ``pretrain=`` other windows in the same layout (typically a
  :class:`~har_datasets.flows.pool.Pool` of many datasets, unlabelled windows included). Fold *k*'s extractor is
  then fitted, without labels, on all of them except the recordings of fold *k*'s test subjects, under any name
  (``<subject>``, ``<dataset>:<subject>``, and the names of datasets with the same recordings, see
  :data:`~har_datasets.flows.SAME_RECORDINGS`).

Without ``pretrain``, extractors are fitted on the labelled training windows (windows kept unlabelled are left out,
as :func:`~har_datasets.evaluation.fit_evaluate` leaves them out).
"""

from __future__ import annotations

import hashlib
import warnings
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Protocol, cast

import numpy as np
from joblib import Parallel, delayed
from pydantic import JsonValue
from sklearn.base import clone

from har_datasets.core.cache import Cache
from har_datasets.core.fingerprint import derive
from har_datasets.core.types import Float32Array, Split
from har_datasets.core.windows import Windows
from har_datasets.evaluation.model_cache import count_loads, fit_key, fit_or_load, model_store, spec_json
from har_datasets.evaluation.splits import Folds
from har_datasets.logging import logger


class Transformer(Protocol):
    """What a feature extractor offers: ``fit(X, y)`` and ``transform(X)`` on ``(n, channels, time)`` windows."""

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> object: ...  # noqa: D102

    def transform(self, X: np.ndarray) -> np.ndarray: ...  # noqa: D102


#: signatures of unfingerprinted windows already computed (they hash every label and subject)
_SIGNATURES: weakref.WeakKeyDictionary[Windows, str] = weakref.WeakKeyDictionary()


def _signature(windows: Windows) -> str:
    """Identity of a window set: its flow fingerprint, else a digest of its shape, labels and subjects."""
    if windows.fingerprint is not None:
        return windows.fingerprint
    if (known := _SIGNATURES.get(windows)) is not None:
        return known
    h = hashlib.sha256(repr(windows.X.shape).encode())
    for a in (windows.y, windows.subjects):
        h.update("\x1f".join(map(str, a.tolist())).encode())
    _SIGNATURES[windows] = out = "unfingerprinted:" + h.hexdigest()[:16]
    return out


def _transform(extractor: Transformer, X: np.ndarray) -> Float32Array:
    return np.asarray(extractor.transform(X), dtype=np.float32)


@dataclass(frozen=True)
class FoldInput:
    """What one fold's learned features are computed from: its extractor, the windows (per scale) and extra columns.

    Small to send to another process (the windows' arrays are shared), which computes the matrix itself.
    """

    extractor: Transformer | Mapping[str, Transformer]
    #: the windows' signals, or one array per scale for per-scale extractors
    X: np.ndarray | Mapping[str, np.ndarray]
    extra: Float32Array | None = None

    def matrix(self) -> Float32Array:
        """The fold's features of every window, float32."""
        if isinstance(self.extractor, Mapping):
            views = cast("Mapping[str, np.ndarray]", self.X)
            F = np.hstack([_transform(e, views[s]) for s, e in self.extractor.items()])
        else:
            F = _transform(self.extractor, cast("np.ndarray", self.X))
        return F if self.extra is None else np.hstack([F, self.extra])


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
        extra: Columns appended to every fold's features (stateless features, see :meth:`with_columns`), float32.

    Fold matrices are float32 and computed when asked for (:meth:`matrix`), never kept: ``fit_evaluate`` computes each
    fold's inside the process that evaluates the fold.
    """

    folds: Folds
    extractors: Mapping[int, Transformer | Mapping[str, Transformer]]
    train_subjects: Mapping[int, list[str]]
    names: list[str]
    signature: str
    n_windows: int
    key: str | None = None
    fit_seconds: Mapping[int, float] = field(default_factory=dict)
    from_cache: tuple[int, ...] = ()
    extra: Float32Array | None = field(default=None, repr=False)

    def __repr__(self) -> str:
        some = next(iter(self.extractors.values()))
        kind = (
            "{" + ", ".join(f"{k}: {type(v).__name__}" for k, v in some.items()) + "}"
            if isinstance(some, Mapping)
            else type(some).__name__
        )
        return f"FoldFeatures({kind}, {self.folds.strategy}, folds={len(self.extractors)}, features={len(self.names)})"

    def extractor(self, fold: int) -> Transformer | Mapping[str, Transformer]:
        """The extractor fitted for ``fold`` (fitted on its training subjects only; one per scale if per scale)."""
        return self.extractors[fold]

    def check(self, windows: Windows, folds: Folds | None = None) -> None:
        """Raise unless these features were fitted on ``windows`` (and on ``folds``, if given).

        Raises:
            ValueError: Different windows, or different folds: some test subject could have been seen in fitting.
        """
        windows = windows.labelled()
        if _signature(windows) != self.signature:
            raise ValueError(f"These features were fitted on other windows than {windows!r}")
        if folds is not None and folds.test != self.folds.test:
            raise ValueError(
                "These features were learned on different folds: some test subjects of the requested folds were "
                "training subjects of the representation. Evaluate on the same folds (leave strategy= unset, or "
                "pass their .folds), or fit_features again for the new folds."
            )

    def fold_input(self, fold: int, windows: Windows) -> FoldInput:
        """What fold ``fold``'s features of ``windows`` are computed from (see :meth:`matrix`).

        Raises:
            ValueError: If these features were fitted on other windows.
        """
        self.check(windows)
        windows = windows.labelled()
        ext = self.extractors[fold]
        X = {s: windows.view(s).X for s in ext} if isinstance(ext, Mapping) else windows.X
        return FoldInput(extractor=ext, X=X, extra=self.extra)

    def matrix(self, fold: int, windows: Windows) -> Float32Array:
        """Features of every labelled window (training and test) from fold ``fold``'s extractor, float32.

        Computed on every call (nothing is kept): a matrix per fold would hold folds times the data.

        Raises:
            ValueError: If these features were fitted on other windows.
        """
        return self.fold_input(fold, windows).matrix()

    def with_columns(self, F: np.ndarray, names: Sequence[str]) -> FoldFeatures:
        """These features plus the same precomputed (stateless, unfitted) columns on every fold.

        For example hand-crafted features alongside the learned ones:
        ``sc.with_columns(*compute_features(windows, "hand_crafted"))``.

        Raises:
            ValueError: If ``F`` does not have one row per (labelled) window.
        """
        if len(F) != self.n_windows or len(names) != np.shape(F)[1]:
            raise ValueError(
                f"Need a ({self.n_windows}, {len(names)}) matrix (one row per labelled window), got {np.shape(F)}"
            )
        F32 = np.ascontiguousarray(F, dtype=np.float32)
        extra = F32 if self.extra is None else np.hstack([self.extra, F32])
        digest = hashlib.sha256(F32.tobytes()).hexdigest()
        key = None if self.key is None else derive(self.key, f"with_columns|{digest}")
        return replace(self, names=[*self.names, *names], key=key, extra=extra)


def _aliases(dataset: str) -> set[str]:
    """``dataset`` and every dataset name for the same recordings (:data:`~har_datasets.flows.SAME_RECORDINGS`)."""
    from har_datasets.flows.pool import SAME_RECORDINGS

    root = SAME_RECORDINGS.get(dataset, dataset)
    return {dataset, root} | {name for name, same in SAME_RECORDINGS.items() if same == root}


def _names(dataset: str, subject: str) -> set[str]:
    """Every name the recordings of ``subject`` of ``dataset`` can have in pretraining windows."""
    out = {subject, *(f"{d}:{subject}" for d in _aliases(dataset))}
    prefix, pooled, rest = subject.partition(":")
    if pooled:  # pooled windows name subjects <dataset>:<subject> already
        out |= {f"{d}:{rest}" for d in _aliases(prefix)}
    return out


def _pretrain_rows(windows: Windows, pretrain: Windows, test: np.ndarray, fold: int) -> np.ndarray:
    """Rows of ``pretrain`` not recorded from the test subjects of the fold, under any of their names.

    Warns when the pretraining windows hold recordings of these windows' dataset, but none of a test subject: a
    subject named differently there would stay in pretraining.
    """
    pre = np.asarray(pretrain.subjects).astype(str)
    present = set(np.unique(pre).tolist())
    held_out = {s: _names(windows.dataset, s) for s in np.unique(windows.subjects[test]).astype(str).tolist()}
    unmatched = [s for s, names in held_out.items() if not names & present]
    if unmatched:
        others = np.unique(windows.subjects).astype(str).tolist()
        if any(_names(windows.dataset, s) & present for s in others):
            warnings.warn(
                f"Fold {fold}: no pretraining windows belong to test subject(s) {unmatched[:10]}, although the "
                f"pretraining windows hold other subjects of {windows.dataset}; if they are named differently there, "
                "their recordings stay in pretraining",
                UserWarning,
                stacklevel=3,
            )
    excluded = np.isin(pre, sorted(set().union(*held_out.values())))
    return np.flatnonzero(~excluded)


def _fit_one(
    extractor: object,
    windows: Windows,
    fold: int,
    split: Split,
    cache: Cache | None,
    spec: str | None,
    pretrain: Windows | None = None,
    rows: np.ndarray | None = None,
) -> tuple[int, Transformer, list[str], float, bool]:
    train, _ = split
    source = windows if pretrain is None else pretrain
    fit_rows = train if rows is None else rows
    subjects = sorted(np.unique(source.subjects[fit_rows]).tolist())
    key = fit_key(source.fingerprint, spec, subjects, fit_rows, kind="features-fit", role="extractor")

    def fit() -> Transformer:
        est = cast("Transformer", clone(extractor))
        if rows is None:
            est.fit(windows.X[train], windows.y[train])
        else:  # unsupervised: the pool's labels (and its unlabelled windows) are not the target's
            est.fit(source.X[rows])
        return est

    meta: dict[str, JsonValue] = {
        "dataset": windows.dataset, "fold": fold, "train_subjects": list(subjects), "kind": "features"
    }  # fmt: skip
    name = type(extractor).__name__
    est, seconds, loaded = fit_or_load(cache, key, fit, what=f"fold {fold}: fitted {name}", meta=meta)
    if not loaded:
        logger.info("fold {}: fitted {} on {} windows in {:.1f}s", fold, name, len(fit_rows), seconds)
    return fold, est, subjects, seconds, loaded


def fit_features(
    windows: Windows,
    extractor: object | Mapping[str, object],
    strategy: str | Folds = "loso",
    *,
    pretrain: Windows | None = None,
    cache: Cache | None = None,
    n_jobs: int | None = None,
) -> FoldFeatures:
    """Fit a learned feature extractor once per outer fold, on that fold's training windows only.

    Args:
        windows: The windows (the extractor sees ``windows.X``; labels are passed too, for supervised extractors).
            Unlabelled windows are left out, so the features belong to ``windows.labelled()``.
        extractor: An unfitted scikit-learn style transformer on ``(n, channels, time)`` windows, e.g.
            :class:`~har_datasets.features.SparseCodingFeatures` or
            ``har_datasets.features.ConvAutoencoderFeatures``. It is cloned per fold. For multi-scale windows,
            a mapping from scale to extractor fits one per scale (scales left out get none).
        strategy: The outer folds (a :class:`~har_datasets.evaluation.splits.Folds` or a strategy name).
        pretrain: Fit the extractors on these windows instead (same channels and length, e.g. a pool of many
            datasets; no labels are used), leaving out fold *k*'s test subjects for fold *k*. Subjects match by
            name, or as ``<dataset>:<subject>`` (how a :class:`~har_datasets.flows.pool.Pool` names them), also
            under the names of datasets with the same recordings (:data:`~har_datasets.flows.SAME_RECORDINGS`). A
            test subject that matches no pretraining windows although others of its dataset do gets a warning.
        cache: With ``Cache(models=True)``, fitted extractors are stored (keyed by windows, extractor and training
            windows) and loaded by later calls on the same folds.
        n_jobs: Folds fitted in parallel (joblib semantics).

    Returns:
        The per-fold fitted extractors, ready for ``fit_evaluate(..., features=...)``.

    Raises:
        ValueError: If ``pretrain`` has another layout than ``windows``.
        KeyError: If a per-scale mapping names a scale the windows do not have.
    """
    windows = windows.labelled()
    folds = Folds.make(windows, strategy) if isinstance(strategy, str) else strategy
    if isinstance(extractor, Mapping):
        return _per_scale(windows, extractor, folds, pretrain, cache, n_jobs)
    if pretrain is not None and pretrain.X.shape[1:] != windows.X.shape[1:]:
        raise ValueError(
            f"pretrain windows {pretrain.X.shape[1:]} do not match {windows.X.shape[1:]}: use the same layout "
            "(for a dataset of a pool, pool.member(name))"
        )
    spec = spec_json(extractor)
    splits = folds.indexed_splits(windows)
    rows = {i: None if pretrain is None else _pretrain_rows(windows, pretrain, test, i) for i, (_, test) in splits}
    store = model_store(cache)
    fitted = Parallel(n_jobs=n_jobs)(
        delayed(_fit_one)(extractor, windows, i, s, store, spec, pretrain, rows[i]) for i, s in splits
    )
    if store is not None:
        count_loads(cache, [bool(loaded) for *_, loaded in fitted])
    first = fitted[0][1]
    names = [str(n) for n in first.get_feature_names_out()] if hasattr(first, "get_feature_names_out") else []
    if not names:
        names = [f"f{k}" for k in range(np.asarray(first.transform(windows.X[:1])).shape[1])]
    fp = windows.fingerprint
    source = "" if pretrain is None else f"|pretrain={_signature(pretrain)}"
    return FoldFeatures(
        folds=folds,
        extractors={f: e for f, e, *_ in fitted},
        train_subjects={f: s for f, _, s, *_ in fitted},
        names=names,
        signature=_signature(windows),
        n_windows=len(windows),
        key=None if fp is None or spec is None else derive(fp, f"fold-features|{spec}{source}|float32"),
        fit_seconds={f: t for f, _, _, t, _ in fitted},
        from_cache=tuple(f for f, *_, loaded in fitted if loaded),
    )


def _per_scale(
    windows: Windows,
    extractors: Mapping[str, object],
    folds: Folds,
    pretrain: Windows | None,
    cache: Cache | None,
    n_jobs: int | None,
) -> FoldFeatures:
    """One extractor per time scale, fitted on that scale's windows; features side by side."""
    unknown = sorted(set(extractors) - set(windows.scales))
    if unknown:
        raise KeyError(f"No time scale(s) {unknown} in {windows!r}; available: {list(windows.scales)}")
    scales = [s for s in windows.scales if s in extractors]
    parts = {
        s: fit_features(
            windows.view(s), extractors[s], folds, pretrain=None if pretrain is None else pretrain.view(s),
            cache=cache, n_jobs=n_jobs,
        )
        for s in scales
    }  # fmt: skip
    first = parts[scales[0]]
    keys = [p.key for p in parts.values()]
    return FoldFeatures(
        folds=folds,
        extractors={f: {s: cast("Transformer", parts[s].extractors[f]) for s in scales} for f in first.extractors},
        train_subjects=first.train_subjects,
        names=[f"{s}/{n}" if s else n for s in scales for n in parts[s].names],
        signature=_signature(windows),
        n_windows=len(windows),
        key=None if any(k is None for k in keys) else derive(";".join(cast("list[str]", keys)), "per-scale"),
        fit_seconds={f: sum(p.fit_seconds.get(f, 0.0) for p in parts.values()) for f in first.extractors},
        from_cache=tuple(sorted(set.intersection(*(set(p.from_cache) for p in parts.values())))),
    )
