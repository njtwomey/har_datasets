from __future__ import annotations

import numpy as np
import pytest
from scipy.special import logsumexp
from sklearn.exceptions import NotFittedError
from sklearn.mixture import GaussianMixture

import har_datasets as hd
from har_datasets.features import UBMFeatures
from har_datasets.features.learned.ubm import ubm_statistics
from har_datasets.models import MAPClassifier


def _problem(seed: int = 0):
    """Two classes in 2-D, a 4-component UBM fitted on both without labels, one frame per window."""
    rng = np.random.default_rng(seed)
    a = rng.normal([0, 0], 1.0, size=(300, 2))
    b = rng.normal([2.5, 1.0], 1.0, size=(300, 2))
    Z, y = np.concatenate([a, b]), np.repeat(["a", "b"], 300)
    gmm = GaussianMixture(4, covariance_type="diag", random_state=0).fit(Z)
    N, F = ubm_statistics(gmm, Z)
    return gmm, Z, y, np.concatenate([N, F.reshape(len(F), -1)], axis=1)


def _log_density(gmm, means, Z):
    var = gmm.covariances_
    # (n, K): log N(z; mean_k, var_k)
    return -0.5 * (((Z[:, None] - means[None]) ** 2 / var[None]).sum(-1) + np.log(2 * np.pi * var).sum(-1)[None])


def test_registration_is_one_relevance_map_step():
    gmm, Z, y, S = _problem()
    r = 5.0
    clf = MAPClassifier(n_components=4, relevance=r).fit(S, y)
    w = gmm.predict_proba(Z).sum(axis=0) / len(Z)
    np.testing.assert_allclose(clf.reference_weights_, w)
    g = gmm.predict_proba(Z)
    for c, name in enumerate(clf.classes_):
        rows = y == name
        n = g[rows].sum(axis=0)
        mean = (g[rows].T @ Z[rows]) / n[:, None]
        alpha = (n / (n + r))[:, None]
        adapted = alpha * mean + (1 - alpha) * gmm.means_  # Reynolds et al. (2000), means only
        np.testing.assert_allclose(gmm.means_ + clf.offsets_[c] * np.sqrt(gmm.covariances_), adapted, atol=1e-10)
        np.testing.assert_allclose(clf.adaptation_[c], alpha[:, 0])
        weights = alpha[:, 0] * n / n.sum() + (1 - alpha[:, 0]) * w  # Reynolds et al. (2000), renormalised
        np.testing.assert_allclose(clf.weights_[c], weights / weights.sum())
    means_only = MAPClassifier(n_components=4, relevance=r, adapt_weights=False).fit(S, y)
    np.testing.assert_allclose(means_only.weights_, np.tile(w, (2, 1)))


def test_scores_are_the_em_bound_of_the_log_likelihood_ratio():
    gmm, Z, y, S = _problem()
    g = gmm.predict_proba(Z)
    ubm = _log_density(gmm, gmm.means_, Z) + np.log(gmm.weights_)
    for adapt_weights in (False, True):
        clf = MAPClassifier(n_components=4, relevance=8.0, adapt_weights=adapt_weights).fit(S, y)
        for c in range(2):
            means = gmm.means_ + clf.offsets_[c] * np.sqrt(gmm.covariances_)
            cls = _log_density(gmm, means, Z) + np.log(clf.weights_[c])
            reference = _log_density(gmm, gmm.means_, Z) + np.log(clf.reference_weights_)
            np.testing.assert_allclose(clf.scores(S)[:, c], (g * (cls - reference)).sum(axis=1), atol=1e-9)
            # against the UBM itself, the score less a term common to every class is a lower bound (Jensen)
            common = g @ (np.log(gmm.weights_) - np.log(clf.reference_weights_))
            exact = logsumexp(cls, axis=1) - logsumexp(ubm, axis=1)
            assert (clf.scores(S)[:, c] - common <= exact + 1e-9).all()


def test_scores_are_the_same_bound_with_full_covariances():
    import copy

    from har_datasets.features.learned.ubm import component_log_likelihoods

    def unwhiten(offset, k):  # whitened (u = v L_k) back to the UBM's space (v = u L_k⁻¹)
        return np.linalg.solve(gmm.precisions_cholesky_[k].T, offset)

    rng = np.random.default_rng(0)
    mix = np.array([[1.0, 0.8], [0.0, 0.6]])
    Z = np.concatenate([rng.normal([0, 0], 1.0, (300, 2)) @ mix, rng.normal([2.0, 1.0], 1.0, (300, 2)) @ mix])
    y = np.repeat(["a", "b"], 300)
    gmm = GaussianMixture(3, covariance_type="full", random_state=0).fit(Z)
    N, F = ubm_statistics(gmm, Z)
    S = np.concatenate([N, F.reshape(len(F), -1)], axis=1)
    clf = MAPClassifier(n_components=3, relevance=8.0).fit(S, y)
    g = N
    reference = copy.deepcopy(gmm)
    reference.weights_ = clf.reference_weights_
    for c in range(2):
        model = copy.deepcopy(gmm)
        model.means_ = gmm.means_ + np.stack([unwhiten(clf.offsets_[c, k], k) for k in range(3)])
        model.weights_ = clf.weights_[c]
        bound = (g * (component_log_likelihoods(model, Z) - component_log_likelihoods(reference, Z))).sum(axis=1)
        np.testing.assert_allclose(clf.scores(S)[:, c], bound, atol=1e-8)
    assert (clf.predict(S) == y).mean() > 0.8


def test_map_classifier_conventions():
    gmm, Z, y, S = _problem()
    clf = MAPClassifier(n_components=4)
    with pytest.raises(NotFittedError):
        clf.predict(S)
    clf.fit(S, y)
    assert (clf.predict(S) == y).mean() > 0.85
    np.testing.assert_allclose(clf.predict_proba(S).sum(axis=1), 1.0)
    assert clf.decision_function(S).shape == (len(S),)  # two classes: one score
    codes = (y == "b").astype(int) + 1
    assert MAPClassifier(n_components=4).fit(S, codes).predict(S[:3]).dtype.kind == "i"
    priors = MAPClassifier(n_components=4, priors=True).fit(S[:400], y[:400])
    assert priors.predict(S[:400]).tolist().count("a") >= MAPClassifier(n_components=4).fit(S[:400], y[:400]).predict(
        S[:400]
    ).tolist().count("a")  # the frequent class gains
    with pytest.raises(ValueError, match="statistics of a 5-component UBM"):
        MAPClassifier(n_components=5).fit(S, y)


def test_ubm_through_fit_features_and_fit_evaluate(windows):
    folds = hd.Folds.make(windows, "kfold-2")
    ubm = UBMFeatures("statistical", n_components=6, dims=6, fs=windows.fs)
    learned = hd.fit_features(windows, ubm, folds, pretrain=windows)  # the UBM never sees a fold's test subjects
    result = hd.fit_evaluate(windows, MAPClassifier(n_components=6, relevance=4.0), features=learned)
    assert result.summary().loc["accuracy", "mean"] > 0.6  # three classes: chance is about a third
