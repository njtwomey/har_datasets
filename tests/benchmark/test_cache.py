from __future__ import annotations

from benchmark.cache import cached_windows
from har_datasets.core.cache import Cache
from har_datasets.flows import Flow, Resample, Window


def test_windows_cache(home, dataset):
    flow = Flow(steps=[Resample(fs=25)], window=Window(size=2, step=1))
    first = cached_windows("synthetic", flow)
    second = cached_windows("synthetic", flow, Cache())  # fresh memory: must come from disk
    assert (first.X == second.X).all()
    assert second.channels == first.channels and second.splits == first.splits
    assert second.fingerprint == first.fingerprint is not None
    assert len(list((home / "cache" / "flows" / "windows").glob("*.npz"))) == 1
