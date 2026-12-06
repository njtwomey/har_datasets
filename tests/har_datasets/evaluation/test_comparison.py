from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import har_datasets as hd
from har_datasets.evaluation import comparison
from har_datasets.evaluation.comparison import Comparison, _holm, _paired_test, nemenyi_cd, scores


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    """Three methods on the synthetic windows (made once for the module: evaluation is the slow part)."""
    from har_datasets.datasets.registry import _REGISTRY

    windows = _REGISTRY["synthetic"](home=tmp_path_factory.mktemp("home")).prepare().window(2.0, 1.0)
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
    np.testing.assert_allclose(_holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])  # step-down, monotone
    np.testing.assert_allclose(_holm([0.5, 0.6]), [1.0, 1.0])  # capped at 1
    np.testing.assert_allclose(_holm([0.2]), [0.2])
    statistic, p, effect, name = _paired_test(np.linspace(0.1, 1.0, 10), "wilcoxon", None)
    assert p < 0.01 and effect == 1.0 and name == "rank_biserial"
    assert _paired_test(np.zeros(5), "wilcoxon", None)[1] == 1.0
    assert nemenyi_cd(4, 14) == pytest.approx(1.25, abs=0.01)  # Demšar (2006), section 3.2.2


def _compare_matrix(monkeypatch, M, **kw):
    """``compare`` on a score matrix (blocks x methods), bypassing the evaluations."""
    module = comparison
    methods = [chr(ord("A") + j) for j in range(M.shape[1])]
    df = pd.DataFrame([{"dataset": "d", "method": m, "block": f"b{i:02d}", "score": float(M[i, j])}
                       for i in range(M.shape[0]) for j, m in enumerate(methods)])  # fmt: skip
    monkeypatch.setattr(module, "scores", lambda results, metric, unit: df)
    monkeypatch.setattr(module, "_nested", lambda results: {"d": dict.fromkeys(methods)})
    return module.compare({"x": None}, "f1_macro", unit="fold", **kw)


def _exact_wilcoxon(d):
    """Two-sided Wilcoxon signed-rank p by enumerating every sign flip of the non-zero differences (mid-ranks)."""
    nz = d[d != 0]
    ranks = stats.rankdata(np.abs(nz))
    signs = (np.arange(2 ** len(nz))[:, None] >> np.arange(len(nz))) & 1
    w = signs @ ranks  # W+ under every relabelling
    observed = ranks[nz > 0].sum()
    return min(1.0, 2 * min((w <= observed + 1e-9).mean(), (w >= observed - 1e-9).mean()))


@pytest.mark.parametrize("ties", [False, True])
def test_statistics_match_scipy(monkeypatch, ties):
    rng = np.random.default_rng(0)
    if ties:  # heavy ties within blocks
        M = rng.integers(0, 3, size=(15, 4)) + np.array([0.0, 0.0, 1.0, 1.0])
    else:
        M = rng.normal(size=(12, 4)) + np.array([0.0, 0.3, 0.6, 0.9])
    n, k = M.shape
    c = _compare_matrix(monkeypatch, M)
    chi2, p = stats.friedmanchisquare(*M.T)
    o = c.omnibus
    assert o is not None and o.statistic == pytest.approx(chi2) and o.p_value == pytest.approx(p)
    assert o.kendall_w == pytest.approx(chi2 / (n * (k - 1)))
    f = (n - 1) * chi2 / (n * (k - 1) - chi2)
    assert o.iman_davenport_f == pytest.approx(f) and o.iman_davenport_p == pytest.approx(
        stats.f.sf(f, k - 1, (k - 1) * (n - 1)))  # fmt: skip
    raw = []
    for pair in c.pairwise:
        d = M[:, ord(pair.a) - 65] - M[:, ord(pair.b) - 65]
        assert pair.p_value == pytest.approx(_exact_wilcoxon(d))
        assert pair.ties == int((d == 0).sum()) and pair.wins + pair.ties + pair.losses == n
        raw.append(pair.p_value)
    np.testing.assert_allclose([p.p_adjusted for p in c.pairwise], _holm(raw))
    for pair in _compare_matrix(monkeypatch, M, test="ttest").pairwise:
        a, b = M[:, ord(pair.a) - 65], M[:, ord(pair.b) - 65]
        assert pair.p_value == pytest.approx(stats.ttest_rel(a, b).pvalue)


@pytest.mark.parametrize("test", ["wilcoxon", "ttest"])
def test_identical_methods_still_compare_and_save(monkeypatch, tmp_path, test):
    same = np.tile(np.random.default_rng(1).normal(size=(8, 1)), (1, 3))
    with pytest.warns(UserWarning, match="Friedman's test is undefined"):
        c = _compare_matrix(monkeypatch, same, test=test)
    assert c.omnibus is None
    assert all(p.p_value == 1.0 and p.ties == 8 and not p.significant for p in c.pairwise)
    assert Comparison.load(c.save(tmp_path / "c.json")) == c
    assert repr(c).startswith("Comparison(")


def test_subjects_without_finite_probabilities_have_no_probabilistic_score(windows):
    from sklearn.base import BaseEstimator, ClassifierMixin

    class FirstRowNaN(ClassifierMixin, BaseEstimator):
        def fit(self, X, y):
            self.classes_ = np.unique(y)
            return self

        def predict_proba(self, X):
            P = np.full((len(X), len(self.classes_)), 1 / len(self.classes_))
            P[0] = np.nan
            return P

        def predict(self, X):
            return np.full(len(X), self.classes_[0])

    with pytest.warns(UserWarning, match="non-finite"):
        nan = hd.fit_evaluate(windows, FirstRowNaN(), features="statistical", strategy="loso")
    fine = hd.fit_evaluate(windows, DummyClassifier(strategy="prior"), features="statistical", strategy="loso")
    assert scores({"nan": nan, "fine": fine}, "log_loss").empty  # every subject's fold had a NaN row
    assert len(scores({"nan": nan, "fine": fine}, "accuracy")) == 2 * 4  # labels are still scored


def test_the_module_is_not_hidden_by_the_function():
    """``compare`` (the function) and ``comparison`` (its module) have different names, so both are reachable."""
    import har_datasets.evaluation.comparison as module

    assert module is comparison and callable(module.compare) and callable(module.scores)
    assert hd.evaluation.compare is module.compare is hd.compare
