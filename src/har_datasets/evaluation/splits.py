"""Evaluation protocols as cross-validation splits over subjects.

Splits are always by subject: windows of one subject never appear on both sides. A :class:`Folds` is a protocol
made concrete (the held-out subjects of every fold), as data: make it once, save it, and pass it as
``strategy=`` to every experiment that must be compared fold by fold (and to anything fitted per fold, such as
learned features or cached models, which are keyed by the training subjects). The functions return
``(train_idx, test_idx)`` pairs, which scikit-learn accepts directly as ``cv=``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from har_datasets.core.dataset import HARDataset
from har_datasets.core.types import Split
from har_datasets.core.windows import Windows
from har_datasets.evaluation.report import EvaluationReport
from har_datasets.logging import logger


def _subjects(source: Windows | HARDataset | Iterable[str]) -> np.ndarray:
    if isinstance(source, Windows):
        values: Iterable[str] = source.subjects.tolist()
    elif isinstance(source, HARDataset):
        values = source.subjects
    else:
        values = source
    return np.unique(np.asarray([str(s) for s in values], dtype=str))


class Folds(BaseModel):
    """Subject-wise folds as data: the test subjects of every fold (training uses the remaining subjects).

    Example::

        folds = Folds.make(ds, "kfold-5")  # from the dataset, so every flow of it gets the same folds
        folds.save("folds.json")
        a = hd.fit_evaluate(windows_a, model, strategy=folds)
        b = hd.fit_evaluate(windows_b, model, strategy=Folds.load("folds.json"))
        c = hd.fit_evaluate(windows_c, other_model, strategy=Folds.from_report(a.report))
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    strategy: str = Field(description="How the folds were made (e.g. kfold-5); informative only")
    test: list[list[str]] = Field(min_length=1, description="Held-out subjects of each fold")

    @model_validator(mode="after")
    def _disjoint(self) -> Self:
        """Every fold tests at least one subject, and no subject is tested in two folds (or twice in one)."""
        seen: dict[str, int] = {}
        for i, subjects in enumerate(self.test):
            if not subjects:
                raise ValueError(f"Fold {i} has no test subjects")
            for s in subjects:
                if s in seen:
                    where = f"twice in fold {i}" if seen[s] == i else f"in folds {seen[s]} and {i}"
                    raise ValueError(
                        f"Subject {s!r} is tested {where}: subject-wise folds test every subject in one fold at most "
                        "(for other splits, pass explicit (train, test) index pairs as strategy=)"
                    )
                seen[s] = i
        return self

    @classmethod
    def make(
        cls,
        source: Windows | HARDataset | Iterable[str],
        strategy: str = "loso",
        *,
        seed: int = 0,
        predefined: Mapping[str, Iterable[str]] | None = None,
    ) -> Folds:
        """Folds over the subjects of ``source``.

        Args:
            source: Windows, a dataset, or subject ids.
            strategy: ``loso``, ``kfold`` / ``kfold-<k>``, ``holdout``, ``predefined`` / ``predefined-<name>``, or
                ``lodo`` (leave one dataset out, for pooled windows whose subjects are ``<dataset>:<subject>``).
            seed: Seed for ``kfold`` and ``holdout`` subject permutations.
            predefined: Named test-subject lists (default: the source's ``splits``).

        Returns:
            The folds. For a given set of subjects and seed they are always the same.

        Raises:
            ValueError: For an unknown strategy or more folds than subjects.
            KeyError: For an unknown predefined split.
        """
        subjects = _subjects(source)
        if strategy == "loso":
            test = [[str(s)] for s in subjects]
        elif m := re.fullmatch(r"kfold(?:-(\d+))?", strategy):
            k = int(m.group(1) or 5)
            if k > len(subjects):
                raise ValueError(f"n_splits={k} > number of subjects ({len(subjects)})")
            groups = np.array_split(np.random.default_rng(seed).permutation(subjects), k)
            test = [sorted(str(s) for s in g) for g in groups]
        elif strategy == "lodo":
            prefixes = sorted({str(s).split(":", 1)[0] for s in subjects})
            if any(":" not in str(s) for s in subjects) or len(prefixes) < 2:
                raise ValueError("lodo needs pooled subjects named <dataset>:<subject>, from at least two datasets")
            test = [sorted(str(s) for s in subjects if str(s).split(":", 1)[0] == p) for p in prefixes]
        elif strategy == "holdout":
            n_test = max(1, round(0.3 * len(subjects)))
            test = [sorted(str(s) for s in np.random.default_rng(seed).permutation(subjects)[:n_test])]
        elif m := re.fullmatch(r"predefined(?:-(\w+))?", strategy):
            name = m.group(1) or "default"
            named = predefined if predefined is not None else getattr(source, "splits", {})
            if name not in named:
                raise KeyError(f"No predefined split {name!r} (have: {sorted(named)})")
            test = [sorted(str(s) for s in named[name])]
        else:
            raise ValueError(f"Unknown strategy {strategy!r}")
        return cls(strategy=strategy, test=test)

    @classmethod
    def from_report(cls, report: EvaluationReport) -> Folds:
        """The folds an evaluation report was made with (to evaluate something else on exactly the same folds).

        Raises:
            ValueError: If the evaluation's folds were not subject-wise (explicit index splits that test a subject in
                several folds).
        """
        return cls(strategy=report.strategy, test=[list(f.test_subjects) for f in report.folds])

    def untested(self, windows: Windows) -> list[str]:
        """The subjects of ``windows`` that no fold tests (sorted)."""
        tested = {s for subjects in self.test for s in subjects}
        return sorted(set(np.unique(windows.subjects).astype(str).tolist()) - tested)

    def indexed_splits(self, windows: Windows) -> list[tuple[int, Split]]:
        """``(fold number, (train_idx, test_idx))`` for every fold that has test windows.

        A fold whose subjects have no windows here (e.g. dropped by a flow) is skipped with a warning, and the
        other folds keep their numbers, so fold ``i`` always means the same subjects.
        """
        out = []
        for i, subjects in enumerate(self.test):
            test = np.isin(windows.subjects, np.asarray(subjects, dtype=str))
            if not test.any():
                logger.warning("Fold {} (test subjects {}) has no windows in {}: skipped", i, subjects, windows)
                continue
            out.append((i, (np.flatnonzero(~test), np.flatnonzero(test))))
        if not out:
            raise ValueError(f"None of the folds' test subjects have windows in {windows!r}")
        return out

    def splits(self, windows: Windows) -> list[Split]:
        """``(train_idx, test_idx)`` pairs (usable as scikit-learn ``cv=``)."""
        return [s for _, s in self.indexed_splits(windows)]

    def save(self, path: str | Path) -> Path:
        """Write the folds as JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2))
        return path

    @classmethod
    def load(cls, path: str | Path) -> Folds:
        """Read folds written by :meth:`save`."""
        return cls.model_validate_json(Path(path).read_text())


def loso(windows: Windows) -> list[Split]:
    """Leave-one-subject-out: one fold per subject."""
    return Folds.make(windows, "loso").splits(windows)


def subject_kfold(windows: Windows, n_splits: int = 5, seed: int = 0) -> list[Split]:
    """K folds over randomly shuffled subjects.

    Raises:
        ValueError: If there are fewer subjects than folds.
    """
    return Folds.make(windows, f"kfold-{n_splits}", seed=seed).splits(windows)


def predefined(windows: Windows, name: str = "default") -> list[Split]:
    """The dataset authors' train/test split.

    Raises:
        KeyError: If the dataset has no such split.
    """
    if name not in windows.splits:
        raise KeyError(f"{windows.dataset} has no predefined split {name!r} (has: {sorted(windows.splits)})")
    return Folds.make(windows, f"predefined-{name}").splits(windows)


def holdout(windows: Windows, test_size: float = 0.3, seed: int = 0) -> list[Split]:
    """A single random subject-wise train/test split."""
    subjects = _subjects(windows)
    n_test = max(1, round(test_size * len(subjects)))
    test = sorted(str(s) for s in np.random.default_rng(seed).permutation(subjects)[:n_test])
    return Folds(strategy="holdout", test=[test]).splits(windows)


def get_splits(windows: Windows, protocol: str) -> list[Split]:
    """Resolve a protocol name (see :meth:`Folds.make`) into ``(train, test)`` pairs."""
    splits = Folds.make(windows, protocol).splits(windows)
    logger.debug("Protocol {} on {}: {} folds", protocol, windows.dataset, len(splits))
    return splits
