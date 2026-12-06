from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from har_datasets.core.info import imu
from har_datasets.core.io import atomic_directory, atomic_write, remove, write_text
from har_datasets.core.persistence import load_model, save_model
from har_datasets.core.windows import Windows


def test_atomic_write_replaces_in_one_piece(tmp_path):
    path = tmp_path / "sub" / "file.bin"
    write_text(path, "old")
    with pytest.raises(RuntimeError), atomic_write(path) as f:
        f.write(b"half a new ")
        raise RuntimeError("interrupted")
    assert path.read_text() == "old"  # the previous version is untouched
    assert [p.name for p in path.parent.iterdir()] == ["file.bin"]  # and no temporary file is left
    with atomic_write(path) as f:
        f.write(b"new")
    assert path.read_text() == "new"


def test_atomic_directory_swaps_a_whole_directory(tmp_path):
    target = tmp_path / "model"
    with atomic_directory(target) as d:
        (d / "a.txt").write_text("1")
    with pytest.raises(RuntimeError), atomic_directory(target) as d:
        (d / "b.txt").write_text("2")
        raise RuntimeError("interrupted")
    assert sorted(p.name for p in target.iterdir()) == ["a.txt"]
    with atomic_directory(target) as d:
        (d / "c.txt").write_text("3")
    assert sorted(p.name for p in target.iterdir()) == ["c.txt"]
    assert [p.name for p in tmp_path.iterdir()] == ["model"]
    remove(target)
    remove(target)  # already gone: fine
    assert not target.exists()


def _windows(value: float, n: int = 2000) -> Windows:
    return Windows(
        X=np.full((n, 3, 64), value, np.float32), y=np.array(["a"] * n), subjects=np.array(["s"] * n),
        sessions=np.zeros(n, np.int32), start=np.zeros(n), purity=np.ones(n), fs=50.0,
        channels=tuple(imu("wrist", modalities=("acc",))), classes=("a",), dataset="d",
    )  # fmt: skip


def _race(fn, n: int = 6) -> list[BaseException]:
    """Run ``fn(i)`` in ``n`` threads released together; the errors they raised."""
    barrier = threading.Barrier(n)

    def run(i: int) -> BaseException | None:
        barrier.wait()
        try:
            fn(i)
        except BaseException as exc:  # collected for the assertion
            return exc
        return None

    with ThreadPoolExecutor(n) as pool:
        return [e for e in pool.map(run, range(n)) if e is not None]


def test_concurrent_windows_saves_leave_one_whole_file(tmp_path):
    path = tmp_path / "w.npz"
    parts = [_windows(float(i)) for i in range(6)]
    for _ in range(3):
        assert _race(lambda i: parts[i].save(path)) == []
        X = Windows.load(path).X
        assert len(np.unique(X)) == 1  # one writer's windows, not a mix
    assert [p.name for p in tmp_path.iterdir()] == ["w.npz"]


def test_concurrent_model_saves_leave_one_loadable_model(tmp_path):
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(60, 3)), np.repeat([0, 1], 30)
    models = [LogisticRegression(C=c).fit(X, y) for c in (0.1, 0.5, 1.0, 2.0, 5.0, 10.0)]
    path = tmp_path / "m"
    for _ in range(3):
        assert _race(lambda i: save_model(models[i], path)) == []
        assert load_model(path).C in {m.C for m in models}
    assert [p.name for p in tmp_path.iterdir()] == ["m"]
