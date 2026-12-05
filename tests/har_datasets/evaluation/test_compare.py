from __future__ import annotations

import numpy as np
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import har_datasets as hd
from har_datasets.evaluation.compare import Comparison, _holm, _paired_test, nemenyi_cd, scores


@pytest.fixture
def results(windows):
    folds = hd.Folds.make(windows, "loso")
    models = {
        "majority": DummyClassifier(strategy="most_frequent"),
        "prior": DummyClassifier(strategy="prior"),
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)),
    }
    return {name: hd.fit_evaluate(windows, m, features="statistical", strategy=folds) for name, m in models.items()}


def test_single_dataset_by_subject(results, tmp_path):
    c = hd.compare(results)
    assert c.unit == "subject" and c.n_blocks == 4 and c.methods == list(results)
    assert c.omnibus is not None and 0 <= c.omnibus.p_value <= 1 and 0 <= c.omnibus.kendall_w <= 1
    assert len(c.pairwise) == 3
    best = c.ranks().index[0]
    assert best == "logistic"
    pair = next(p for p in c.pairwise if p.a == "majority" and p.b == "logistic")
    assert pair.mean_difference < 0 and pair.losses == 4 and pair.ci_low <= pair.mean_difference <= pair.ci_high
    df = c.frame()
    assert list(df.columns) == ["dataset", "method", "block", "score"] and len(df) == 12
    assert c.wide().shape == (4, 3)
    assert Comparison.load(c.save(tmp_path / "c.json")) == c
    assert "best='logistic'" in repr(c)


def test_reference_units_and_direction(results):
    c = hd.compare(results, reference="logistic", unit="fold")
    assert [(p.a, p.b) for p in c.pairwise] == [("logistic", "majority"), ("logistic", "prior")]
    lower = hd.compare(results, "log_loss")
    assert not lower.higher_is_better and lower.ranks().index[0] == "logistic"
    seg = hd.compare(results, "segment_f1_50")
    assert seg.n_blocks == 4
    with pytest.raises(ValueError, match="corrected_ttest"):
        hd.compare(results, test="corrected_ttest")
    assert hd.compare(results, unit="fold", test="corrected_ttest").pairwise[0].effect_size_name == "cohen_dz"


def test_several_datasets(results):
    nested = {"one": results, "two": results}
    c = hd.compare(nested)
    assert c.unit == "dataset" and c.datasets == ["one", "two"] and c.n_blocks == 2
    df = scores(nested, unit="subject")
    assert len(df) == 2 * 3 * 4
    with pytest.raises(ValueError, match="methods"):
        hd.compare({"one": results, "two": {"majority": results["majority"]}})


def test_pairing_is_checked(results, windows):
    fewer = windows[windows.subjects != "0"]
    other = hd.fit_evaluate(fewer, DummyClassifier(), features="statistical", strategy="loso")
    with pytest.raises(ValueError, match="different subjects"):
        hd.compare({"all": results["majority"], "fewer": other})
    kfold = hd.fit_evaluate(windows, DummyClassifier(), features="statistical", strategy="kfold-2")
    with pytest.raises(ValueError, match="different folds"):
        hd.compare({"loso": results["majority"], "kfold": kfold}, unit="fold")


def test_statistics():
    np.testing.assert_allclose(_holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    statistic, p, effect, name = _paired_test(np.linspace(0.1, 1.0, 10), "wilcoxon", None)
    assert p < 0.01 and effect == 1.0 and name == "rank_biserial"
    assert _paired_test(np.zeros(5), "wilcoxon", None)[1] == 1.0
    assert nemenyi_cd(4, 14) == pytest.approx(1.25, abs=0.01)  # Demšar (2006), section 3.2.2
