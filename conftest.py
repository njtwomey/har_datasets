"""Test collection for the whole repository.

* Doctests are collected only from source modules that have one (``>>>``), and never from modules whose
  optional extra (``viz``: matplotlib, ``torch``: torch and lightning) is not installed, so the core installs
  and tests on its own.
* Doctests get small synthetic data under the names their examples use (see :func:`doctest_examples`).
"""

from __future__ import annotations

import importlib.util
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).parent / "src"

#: modules that need an extra which is not installed
collect_ignore_glob: list[str] = []
if importlib.util.find_spec("matplotlib") is None:
    collect_ignore_glob.append("src/har_datasets/viz/*")
if importlib.util.find_spec("torch") is None or importlib.util.find_spec("lightning") is None:
    collect_ignore_glob.append("src/har_datasets/models/deep/*")


def pytest_ignore_collect(collection_path: Path, config: pytest.Config) -> bool | None:
    """Skip importing source modules without a doctest: most of them, and the slowest to import."""
    if (
        collection_path.suffix == ".py"
        and SRC in collection_path.parents
        and ">>>" not in collection_path.read_text(encoding="utf-8")
    ):
        return True
    return None  # let pytest decide (never False: that would override --ignore and collect_ignore_glob)


@pytest.fixture(scope="session")
def doctest_examples(tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    """What the docstring examples refer to, built from a small synthetic dataset.

    * ``hd`` (the package) and ``np``;
    * ``ds``: a dataset of 4 subjects with a wrist accelerometer and gyroscope (placement ``wrist``, 50 Hz) and
      three activities (walking, sitting, running);
    * ``windows``: its 2 s windows; ``new_windows``: those of subject 3, as if recorded later;
    * ``model``: a scikit-learn classifier;
    * ``source_windows`` and ``target_windows``: the windows, and the same windows with the device turned.
    """
    from sklearn.ensemble import RandomForestClassifier

    import har_datasets as hd
    from har_datasets import DatasetBuilder, DatasetInfo, RawSession, RemoteFile
    from har_datasets.core.info import imu
    from har_datasets.transforms.orientation import rotate

    class Example(DatasetBuilder):
        info = DatasetInfo(
            name="example", title="Synthetic data for the docstring examples", authors="Nobody", year=2026,
            homepage="https://example.org", citation="@misc{example}", fs=50.0, n_subjects=4,
            channels=imu("wrist", modalities=("acc", "gyro")),
            labels={"1": "walking", "2": "sitting", "3": "running"},
            files=(RemoteFile(url="https://example.org/none.zip", filename="none.zip"),),
        )  # fmt: skip

        def download(self) -> Path:
            return self.raw_dir

        def generate_sessions(self, root: Path) -> Iterator[RawSession]:
            rng = np.random.default_rng(0)
            t = np.arange(1000) / self.info.fs
            for subject in range(4):
                parts, labels = [], []
                for label, freq, amp in [("1", 2.0, 1.0), ("2", 0.0, 0.0), ("3", 3.5, 2.5)]:
                    part = amp * np.sin(2 * np.pi * freq * t)[:, None] + 0.05 * rng.standard_normal((len(t), 6))
                    part[:, 2] += 9.81
                    parts.append(part)
                    labels += [label] * len(t)
                yield RawSession(subject=str(subject), data=np.concatenate(parts), labels=labels)

    ds = Example(home=tmp_path_factory.mktemp("doctest_home")).prepare()
    windows = ds.window(2.0, 1.0)
    turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # 90 degrees about z
    return {
        "hd": hd,
        "np": np,
        "ds": ds,
        "windows": windows,
        "new_windows": windows[windows.subjects == "3"],
        "model": RandomForestClassifier(n_estimators=10, random_state=0),
        "source_windows": windows,
        "target_windows": rotate(windows, turn),
    }


@pytest.fixture(autouse=True)
def _doctest_namespace(request: pytest.FixtureRequest) -> None:
    """Make :func:`doctest_examples` available to every doctest (only doctests live under ``src/``)."""
    if SRC in Path(request.node.path).parents:
        request.getfixturevalue("doctest_namespace").update(request.getfixturevalue("doctest_examples"))
