"""Evaluation protocols as cross-validation splits over subjects.

Every function returns a list of ``(train_idx, test_idx)`` pairs, which scikit-learn accepts directly as
``cv=``. Splits are always by subject: windows of one subject never appear on both sides.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

import numpy as np

from har_datasets.core.types import Split
from har_datasets.core.windows import Windows
from har_datasets.logging import logger


def loso(windows: Windows) -> list[Split]:
    """Leave-one-subject-out: one fold per subject.

    Args:
        windows: The windows to split.

    Returns:
        One ``(train, test)`` pair per subject.
    """
    return [_split(windows, [s]) for s in np.unique(windows.subjects)]


def subject_kfold(windows: Windows, n_splits: int = 5, seed: int = 0) -> list[Split]:
    """K folds over randomly shuffled subjects.

    Args:
        windows: The windows to split.
        n_splits: Number of folds.
        seed: Seed for the subject permutation.

    Returns:
        ``n_splits`` ``(train, test)`` pairs.

    Raises:
        ValueError: If there are fewer subjects than folds.
    """
    subjects = np.unique(windows.subjects)
    if n_splits > len(subjects):
        raise ValueError(f"n_splits={n_splits} > number of subjects ({len(subjects)})")
    folds = np.array_split(np.random.default_rng(seed).permutation(subjects), n_splits)
    return [_split(windows, f) for f in folds]


def predefined(windows: Windows, name: str = "default") -> list[Split]:
    """The dataset authors' train/test split.

    Args:
        windows: The windows to split.
        name: Name of the predefined split in the dataset metadata.

    Returns:
        A single ``(train, test)`` pair.

    Raises:
        KeyError: If the dataset has no such split.
    """
    if name not in windows.splits:
        raise KeyError(f"{windows.dataset} has no predefined split {name!r} (has: {sorted(windows.splits)})")
    return [_split(windows, windows.splits[name])]


def holdout(windows: Windows, test_size: float = 0.3, seed: int = 0) -> list[Split]:
    """A single random subject-wise train/test split.

    Args:
        windows: The windows to split.
        test_size: Fraction of subjects held out.
        seed: Seed for the subject permutation.

    Returns:
        A single ``(train, test)`` pair.
    """
    subjects = np.unique(windows.subjects)
    n_test = max(1, round(test_size * len(subjects)))
    return [_split(windows, np.random.default_rng(seed).permutation(subjects)[:n_test])]


def get_splits(windows: Windows, protocol: str) -> list[Split]:
    """Resolve a protocol name.

    Args:
        windows: The windows to split.
        protocol: ``loso``, ``kfold`` / ``kfold-<k>``, ``predefined`` / ``predefined-<name>`` or ``holdout``.

    Returns:
        The ``(train, test)`` pairs.

    Raises:
        ValueError: If the protocol is unknown.
    """
    if protocol == "loso":
        splits = loso(windows)
    elif m := re.fullmatch(r"kfold(?:-(\d+))?", protocol):
        splits = subject_kfold(windows, n_splits=int(m.group(1) or 5))
    elif m := re.fullmatch(r"predefined(?:-(\w+))?", protocol):
        splits = predefined(windows, m.group(1) or "default")
    elif protocol == "holdout":
        splits = holdout(windows)
    else:
        raise ValueError(f"Unknown protocol {protocol!r}")
    logger.debug("Protocol {} on {}: {} folds", protocol, windows.dataset, len(splits))
    return splits


def _split(windows: Windows, test_subjects: Iterable[str]) -> Split:
    test = np.isin(windows.subjects, np.asarray(list(test_subjects), dtype=str))
    if not test.any():
        raise ValueError(f"None of the test subjects {list(test_subjects)} have windows")
    return np.flatnonzero(~test), np.flatnonzero(test)
