from __future__ import annotations

import numpy as np
import pytest
from scipy.special import logsumexp
from sklearn.mixture import GaussianMixture

from har_datasets.features import StatisticalFeatures, UBMFeatures
from har_datasets.features.learned.ubm import component_log_likelihoods, ubm_statistics


def _gmm(seed: int = 0, k: int = 3, d: int = 2) -> tuple[GaussianMixture, np.ndarray]:
    rng = np.random.default_rng(seed)
    Z = np.concatenate([rng.normal(c, 1.0, size=(200, d)) for c in range(k)]) * 3
    return GaussianMixture(k, covariance_type="diag", random_state=0).fit(Z), Z


def test_statistics_match_a_loop():
    gmm, Z = _gmm()
    frames = Z[:12]
    N, F = ubm_statistics(gmm, frames, frames_per_window=4)
    g = gmm.predict_proba(frames)
    sd = np.sqrt(gmm.covariances_)
    for i in range(3):
        rows = range(4 * i, 4 * i + 4)
        np.testing.assert_allclose(N[i], sum(g[t] for t in rows), atol=1e-9)
        for k in range(3):
            loop = sum(g[t, k] * (frames[t] - gmm.means_[k]) / sd[k] for t in rows)
            np.testing.assert_allclose(F[i, k], loop, atol=1e-8)
    far = ubm_statistics(gmm, np.full((1, 2), 1e3))[0]
    assert (far == 0).sum() >= 1  # posteriors that are noise are 0, not 1e-300
    with pytest.raises(ValueError, match="whole windows"):
        ubm_statistics(gmm, Z[:10], frames_per_window=4)


@pytest.mark.parametrize("covariance_type", ["full", "tied", "diag", "spherical"])
def test_statistics_and_log_likelihoods_for_any_covariance(covariance_type):
    from scipy.stats import multivariate_normal

    rng = np.random.default_rng(1)
    Z = rng.normal(size=(300, 3)) @ np.array([[1.0, 0.6, 0.0], [0.0, 1.0, 0.4], [0.0, 0.0, 0.5]])
    gmm = GaussianMixture(3, covariance_type=covariance_type, random_state=0).fit(Z)
    cov = gmm.covariances_
    full = {
        "full": lambda: cov,
        "tied": lambda: np.stack([cov] * 3),
        "diag": lambda: np.stack([np.diag(c) for c in cov]),
        "spherical": lambda: np.stack([c * np.eye(3) for c in cov]),
    }[covariance_type]()
    ll = component_log_likelihoods(gmm, Z[:20])
    for k in range(3):
        expected = np.log(gmm.weights_[k]) + multivariate_normal(gmm.means_[k], full[k]).logpdf(Z[:20])
        np.testing.assert_allclose(ll[:, k], expected, rtol=1e-9)
    np.testing.assert_allclose(logsumexp(ll, axis=1), gmm.score_samples(Z[:20]))
    N, F = ubm_statistics(gmm, Z[:20])
    g = np.where(gmm.predict_proba(Z[:20]) < 1e-10, 0.0, gmm.predict_proba(Z[:20]))
    np.testing.assert_allclose(N, g)
    for k in range(3):
        # whitened: |F_k / γ_k|² is the Mahalanobis distance from the component's mean
        residual = Z[:20] - gmm.means_[k]
        mahalanobis = np.einsum("nd,de,ne->n", residual, np.linalg.inv(full[k]), residual)
        seen = g[:, k] > 1e-6
        np.testing.assert_allclose(((F[seen, k] / g[seen, k : k + 1]) ** 2).sum(axis=1), mahalanobis[seen], rtol=1e-6)


def test_ubm_features_statistics_frames_and_supervectors(windows):
    fs = windows.fs
    ubm = UBMFeatures("statistical", n_components=4, dims=5, fs=fs, max_frames=2_000).fit(windows.X)
    S = ubm.transform(windows.X[:7])
    assert S.shape == (7, 4 + 4 * 5) and list(ubm.get_feature_names_out()[:5]) == ["n00", "n01", "n02", "n03", "f00_00"]
    np.testing.assert_allclose(S[:, :4].sum(axis=1), 1.0)  # one frame per window: the posteriors sum to one
    assert ubm.score_samples(windows.X[:7]).shape == (7,)

    framed = UBMFeatures("statistical", n_components=4, dims=5, fs=fs, frame=0.5, hop=0.25).fit(windows.X)
    m = framed.frames_per_window_
    assert m == (windows.X.shape[2] - round(0.5 * fs)) // round(0.25 * fs) + 1
    N, F = framed.statistics(windows.X[:3])
    np.testing.assert_allclose(N.sum(axis=1), m)  # occupancies add up to the window's frames
    Z = framed.project(windows.X[:3])
    N1, F1 = ubm_statistics(framed.gmm_, Z[m : 2 * m], m)  # the second window's frames, alone
    np.testing.assert_allclose(N1[0], N[1]) and np.testing.assert_allclose(F1[0], F[1])

    sv = framed.set_params(output="supervector").transform(windows.X[:3])
    w = framed.gmm_.weights_
    alpha = N / (N + 4.0)
    weights = alpha * N / m + (1 - alpha) * w
    np.testing.assert_allclose(sv[:, :4], weights / weights.sum(axis=1, keepdims=True))
    np.testing.assert_allclose(sv[:, 4:], (F / (N + 4.0)[..., None] * np.sqrt(w)[None, :, None]).reshape(3, -1))
    assert list(framed.get_feature_names_out()[[0, 4]]) == ["w00", "m00_00"]
    with pytest.raises(ValueError, match="do not fit"):
        UBMFeatures(fs=fs, frame=100.0).fit(windows.X)
    with pytest.raises(ValueError, match="fitted on"):
        ubm.transform(windows.X[:2, :2])


def test_specialise_is_one_unlabelled_map_step(windows):
    ubm = UBMFeatures("statistical", n_components=4, dims=5, fs=windows.fs).fit(windows.X)
    some = windows.X[windows.y == windows.y[0]]
    r = 8.0
    site = ubm.specialise(some, relevance=r)
    N, F = ubm.statistics(some)
    n, f = N.sum(axis=0), F.sum(axis=0)
    gmm, sd = ubm.gmm_, np.sqrt(ubm.gmm_.covariances_)
    Z = ubm.project(some)
    g = gmm.predict_proba(Z)
    alpha = (n / (n + r))[:, None]
    mean = (g.T @ Z) / np.maximum(g.sum(axis=0), 1e-300)[:, None]
    expected = np.where(n[:, None] > 0, alpha * mean + (1 - alpha) * gmm.means_, gmm.means_)
    np.testing.assert_allclose(site.gmm_.means_, expected, atol=1e-6)
    np.testing.assert_allclose(site.gmm_.means_, gmm.means_ + f / (n + r)[:, None] * sd)
    weights = alpha[:, 0] * n / n.sum() + (1 - alpha[:, 0]) * gmm.weights_
    np.testing.assert_allclose(site.gmm_.weights_, weights / weights.sum())
    assert site.gmm_ is not ubm.gmm_ and not np.allclose(site.gmm_.means_, ubm.gmm_.means_)  # the original is kept
    assert site.score_samples(some).mean() > ubm.score_samples(some).mean()  # it explains the population better
    means_only = ubm.specialise(some, relevance=r, adapt_weights=False)
    np.testing.assert_allclose(means_only.gmm_.weights_, gmm.weights_)
    assert site.transform(windows.X[:3]).shape == ubm.transform(windows.X[:3]).shape

    full = UBMFeatures("statistical", n_components=3, dims=4, fs=windows.fs, covariance_type="full").fit(windows.X)
    moved = full.specialise(some, relevance=r)
    Z = full.project(some)
    g = full.gmm_.predict_proba(Z)
    g = np.where(g < 1e-10, 0.0, g)
    n = g.sum(axis=0)
    alpha = (n / (n + r))[:, None]
    mean = (g.T @ Z) / np.maximum(n, 1e-300)[:, None]  # a component no window visits does not move
    expected = alpha * mean + (1 - alpha) * full.gmm_.means_
    np.testing.assert_allclose(moved.gmm_.means_, expected, atol=1e-6)  # the same MAP step, whatever the covariance


def test_specialise_iterates_with_the_ubm_as_prior(windows):
    ubm = UBMFeatures("statistical", n_components=4, dims=5, fs=windows.fs).fit(windows.X)
    some = windows.X[windows.y == windows.y[0]]
    r = 4.0
    one, two = ubm.specialise(some, r), ubm.specialise(some, r, n_iter=2)
    Z = ubm.project(some)
    g = one.gmm_.predict_proba(Z)  # the second step's posteriors: under the once-adapted model
    g = np.where(g < 1e-10, 0.0, g)
    n = g.sum(axis=0)
    np.testing.assert_allclose(two.gmm_.means_, (g.T @ Z + r * ubm.gmm_.means_) / (n + r)[:, None], atol=1e-9)
    alpha = n / (n + r)
    weights = alpha * n / n.sum() + (1 - alpha) * ubm.gmm_.weights_
    np.testing.assert_allclose(two.gmm_.weights_, weights / weights.sum())


def test_fit_samples_at_random_or_evenly_over_groups(windows):
    from har_datasets.features.learned.ubm import even_shares

    assert even_shares([1000, 10, 500], 300).tolist() == [145, 10, 145]
    assert even_shares([3, 4], 100).tolist() == [3, 4]
    everything = UBMFeatures("statistical", n_components=2, dims=3, fs=windows.fs, max_frames=None).fit(windows.X)
    sampled = UBMFeatures("statistical", n_components=2, dims=3, fs=windows.fs, max_frames=100).fit(windows.X)
    assert not np.allclose(everything.mean_, sampled.mean_)  # the scaling saw different windows
    big = np.isin(windows.subjects, np.unique(windows.subjects)[:3])
    groups = np.where(big, "big", "small")
    X = np.concatenate([windows.X[big]] * 10 + [windows.X[~big]])  # the "small" group: a minority
    g = np.concatenate([groups[big]] * 10 + [groups[~big]])
    by_group = UBMFeatures("statistical", n_components=2, dims=3, fs=windows.fs, max_frames=2 * int((~big).sum()))
    by_group.fit(X, groups=g)
    small = StatisticalFeatures().fit(windows.X[~big]).transform(windows.X[~big]).mean(axis=0)
    uniform = UBMFeatures("statistical", n_components=2, dims=3, fs=windows.fs, max_frames=2 * int((~big).sum()))
    uniform.fit(X)
    # half of the balanced sample is the small group, against a tenth or so of the uniform one
    assert np.abs(by_group.mean_ - small).sum() < np.abs(uniform.mean_ - small).sum()
    with pytest.raises(ValueError, match="groups has"):
        by_group.fit(X, groups=g[:5])


def test_outputs_combine(windows):
    ubm = UBMFeatures("statistical", n_components=4, dims=5, fs=windows.fs, frame=0.5).fit(windows.X)
    X = windows.X[:6]
    T = ubm.frames_per_window_
    outputs = ("statistics", "supervector", "posteriors", "log_likelihood")
    parts = {o: ubm.set_params(output=o).transform(X) for o in outputs}
    N = parts["statistics"][:, :4]
    np.testing.assert_allclose(parts["posteriors"], N / T)
    ll = component_log_likelihoods(ubm.gmm_, ubm.project(X)).reshape(6, T, 4).mean(axis=1)
    np.testing.assert_allclose(parts["log_likelihood"], ll)
    both = ubm.set_params(output=("supervector", "log_likelihood"))
    np.testing.assert_allclose(both.transform(X), np.hstack([parts["supervector"], parts["log_likelihood"]]))
    names = both.get_feature_names_out()
    assert len(names) == 4 + 4 * 5 + 4 and names[-1] == "ll03" and names[0] == "w00"
    assert list(ubm.set_params(output="posteriors").get_feature_names_out()) == ["p00", "p01", "p02", "p03"]
    with pytest.raises(ValueError, match="one or more of"):
        UBMFeatures(fs=windows.fs, output=("statistics", "nope")).fit(X)


def test_ubm_features_survive_non_finite_features(windows):
    X = windows.X.copy()
    X[:5] = 0.0  # constant windows: some statistics (skewness, kurtosis) are not finite
    ubm = UBMFeatures("statistical", n_components=3, dims=4, fs=windows.fs).fit(X)
    assert np.isfinite(ubm.transform(X[:10])).all()
