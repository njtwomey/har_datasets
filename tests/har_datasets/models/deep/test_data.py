from __future__ import annotations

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
