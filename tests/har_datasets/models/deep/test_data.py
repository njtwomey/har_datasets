from __future__ import annotations

import warnings

import numpy as np
import pytest


def test_datamodule_subject_wise_validation(windows):
    pytest.importorskip("lightning")
    from har_datasets.models.deep import HARDataModule

    dm = HARDataModule.from_windows(windows, val_fraction=0.25, batch_size=32)
    train_subjects = set(windows.subjects[dm.train_idx])
    val_subjects = set(windows.subjects[dm.val_idx])
    assert val_subjects and not train_subjects & val_subjects
    x, y = next(iter(dm.train_dataloader()))
    assert x.shape == (32, windows.X.shape[1], windows.X.shape[2])
    assert abs(float(dm.standardiser(windows.X[dm.train_idx]).mean())) < 1e-3


def test_random_validation_windows_are_flagged(windows):
    pytest.importorskip("lightning")
    from har_datasets.models.deep import HARDataModule

    with pytest.warns(UserWarning, match="no subjects were given"):
        HARDataModule(windows.X, windows.y, val_fraction=0.25)
    two = np.isin(windows.subjects, ["0", "1"])
    with pytest.warns(UserWarning, match=r"only 2 subject\(s\)"):
        HARDataModule(windows.X[two], windows.y[two], subjects=windows.subjects[two], val_fraction=0.25)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        HARDataModule(windows.X, windows.y, subjects=windows.subjects, val_fraction=0.25)
