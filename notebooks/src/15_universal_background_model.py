# %% [markdown]
# # 15 · A universal background model: a profile of movement, and adapting it
#
# Speaker verification has long used a simple recipe for learning from little labelled data (Reynolds, Quatieri &
# Dunn, 2000):
#
# 1. **A universal background model (UBM).** Describe short stretches of speech with features and fit one large
#    Gaussian mixture to many speakers' features, by EM and **without labels**. Its components carve the feature space
#    into regions that recur across everyone.
# 2. **Registration.** To learn one speaker, take *one* EM step from the UBM on that speaker's data, with the UBM as the
#    prior (a maximum a posteriori, MAP, step). Each component moves towards the speaker by ``α = N / (N + r)``, where
#    ``N`` is how much of the speaker's data the component explains and ``r`` (the *relevance*) how much evidence it
#    takes to move halfway. Components the speaker uses move; the others stay the UBM's.
# 3. **Scoring.** New data belongs to whichever registered model explains it best, relative to the UBM.
#
# Here the data are **accelerometer windows from every body site of every dataset**: the UBM is a profile of how
# bodies move, wherever the sensor sits. The same MAP step then adapts it, still without labels, to **one site**
# (the wrist, the chest, the ankle), and finally to each **activity**, with labels. The target is mHealth, whose
# subjects wore accelerometers at the ankle, chest and wrist; the UBM never sees mHealth.
#
# The pieces:
#
# * ``UBMFeatures`` describes each window with a feature set, puts the features on one scale, keeps their ``dims``
#   main components (PCA) and fits the mixture (``n_components``, ``covariance_type``). Each window becomes its
#   **statistics** against it: per component *k*, the occupancy ``N_k`` (the window's posterior, or responsibility,
#   for the component) and ``F_k`` (where the window sits relative to the component's mean, in its standard
#   deviations). It can also give each window's posteriors, its per-component log-likelihoods
#   ``log w_k + log N(x; μ_k, Σ_k)`` or its own MAP-adapted supervector, as features for any classifier.
# * ``ubm.specialise(windows)`` adapts the UBM to a population by MAP-EM, without labels.
# * ``MAPClassifier`` registers every activity by one MAP step (the components' **means and weights** move) and
#   scores each window against every activity.

# %%
import copy
import os
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")  # keep the tutorial output readable (set before importing the libraries)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import har_datasets as hd
from har_datasets.features import Extractor, FeatureSet, UBMFeatures, compute_features
from har_datasets.features.learned.ubm import even_shares, ubm_statistics
from har_datasets.flows import Pool, Window
from har_datasets.models import MAPClassifier
from har_datasets.viz.style import (
    INK,
    INK_SECONDARY,
    MUTED,
    SERIES,
    SURFACE,
    legend_above,
    style_axes,
    title,
)

# The default data location (./.data_caches) is relative to the working directory: run from the repo root.
while not Path("pyproject.toml").exists() and Path.cwd() != Path.cwd().parent:
    os.chdir("..")

pd.set_option("display.precision", 3)
plt.rcParams["figure.dpi"] = 100
cache = hd.Cache(models=True)

# ## 1 · The idea in two dimensions
#
# Three made-up activities in a two-dimensional feature space. *A* and *B* meet in the middle (a posture both pass
# through, say): *A*'s points sit on its left, *B*'s on its right. *C* has a region of its own. A four-component UBM
# is fitted to all the points without their labels (the grey circles span two standard deviations; a cross marks
# each mean). Each panel registers one activity: an arrow shows where a component's mean moved, and the dot's area is
# the component's weight in the activity's model.

# %%
rng = np.random.default_rng(0)
regions = {"A": [(0, 0), (2, 1)], "B": [(3, 1), (4.5, -1.5)], "C": [(-1, 3.5)]}
Z = np.concatenate([rng.normal(c, 0.6, size=(150, 2)) for cs in regions.values() for c in cs])
y_toy = np.concatenate([[name] * 150 * len(cs) for name, cs in regions.items()])
ubm_2d = GaussianMixture(4, covariance_type="diag", random_state=0).fit(Z)
N, F = ubm_statistics(ubm_2d, Z)
S_toy = np.concatenate([N, F.reshape(len(F), -1)], axis=1)
toy = MAPClassifier(n_components=4, relevance=16).fit(S_toy, y_toy)

sd = np.sqrt(ubm_2d.covariances_)
fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharex=True, sharey=True, layout="constrained")
for c, (ax, name) in enumerate(zip(axes, toy.classes_, strict=True)):
    ax.scatter(*Z[y_toy != name].T, s=4, color=MUTED)
    ax.scatter(*Z[y_toy == name].T, s=4, color=SERIES[c], alpha=0.5)
    for k in range(4):
        mean = ubm_2d.means_[k]
        ax.add_patch(Ellipse(mean, 4 * sd[k, 0], 4 * sd[k, 1], fill=False, edgecolor=INK_SECONDARY, linewidth=0.8))
        ax.scatter(*mean, marker="x", s=30, color=INK, linewidth=1, zorder=3)
        moved = mean + toy.offsets_[c, k] * sd[k]
        if np.linalg.norm(moved - mean) > 0.1:
            ax.annotate("", xy=moved, xytext=mean, arrowprops={"arrowstyle": "->", "color": INK, "linewidth": 1.2})
        ax.scatter(*moved, s=600 * toy.weights_[c, k], color=SERIES[c], edgecolor=INK, linewidth=0.8, zorder=4)
    ax.set_aspect("equal")
    style_axes(ax, grid=None)
    title(ax, f"registering {name}")
dot = {"marker": "o", "linestyle": ""}
handles = [
    Line2D([], [], **dot, markersize=5, color=SERIES[c], label=f"{n}'s points") for c, n in enumerate(toy.classes_)
]
handles += [
    Line2D([], [], **dot, markersize=5, color=MUTED, label="the others' points"),
    Line2D([], [], marker="x", linestyle="", color=INK, label="a UBM mean (circle: 2 sd)"),
    Line2D([], [], **dot, markersize=9, color=SURFACE, markeredgecolor=INK, label="registered mean (area: weight)"),
]
fig.legend(handles=handles, loc="outside upper center", ncols=6, frameon=False)
plt.show()
print("accuracy on the toy points:", (toy.predict(S_toy) == y_toy).mean())
pd.DataFrame(toy.weights_, index=toy.classes_, columns=[f"component {k}" for k in range(4)]).round(2)

# %% [markdown]
# Each activity keeps most of its weight on the components it uses; components it never visits keep the UBM's mean
# and get a small weight. Weights carry most of the information here: three of the components each sit on one
# activity, so their means have nowhere to move. The means matter where activities meet: the UBM fitted one
# component to the region *A* and *B* share, and registration pulls its mean to the left for *A* and to the right for
# *B*. A point there is told apart by which side it falls on. Classifying compares how much better each activity's
# model explains a point than the UBM does.
#
# ## 2 · Every accelerometer, at every site
#
# One pool per body site: every downloaded dataset with an accelerometer there, at 25 Hz, in 5.12 s windows, end to
# end (no overlap) and **unlabelled windows included**. mHealth is left out of all of them. Thirteen sites:

# %%
SITES = ["wrist", "thigh", "ankle", "lower_back", "chest", "hip", "upper_arm", "upper_back", "knee", "waist",
         "forearm", "shin", "pocket"]  # fmt: skip
SIZE = 5.12
parts, site_of, subject_of = [], [], []
for site in SITES:
    P = Pool(
        description=f"{site} accelerometers, 25 Hz, {SIZE} s windows",
        sites=[site],
        modalities=["acc"],
        fs=25,
        window=Window(size=SIZE, step=SIZE, keep_unlabelled=True),
    )(cache=cache)
    keep = ~np.char.startswith(P.subjects.astype(str), "mhealth:")
    parts.append(P.X[keep])
    site_of += [site] * int(keep.sum())
    subject_of += P.subjects[keep].tolist()
X_pool, site_of, subject_of = np.concatenate(parts), np.array(site_of), np.array(subject_of)
dataset_of = np.array([s.split(":")[0] for s in subject_of])
del parts
composition = (
    pd.DataFrame({"site": site_of, "dataset": dataset_of})
    .groupby("site", sort=False)
    .agg(
        windows=("dataset", "size"), hours=("dataset", lambda d: len(d) * SIZE / 3600), datasets=("dataset", "nunique")
    )
)
print(f"{len(X_pool):,} windows, {len(X_pool) * SIZE / 3600:,.0f} hours, {X_pool.shape[1]} channels")
composition.round(1).T

# %% [markdown]
# The target: mHealth's labelled windows at each of its three sites (5.12 s, half overlapping), five folds by subject.

# %%
TARGET_SITES = ["ankle", "chest", "wrist"]
targets = {
    site: Pool(sites=[site], modalities=["acc"], fs=25, window=Window(size=SIZE, step=SIZE / 2))
    .member("mhealth", cache=cache)
    .labelled()
    for site in TARGET_SITES
}
folds = hd.Folds.make(targets["wrist"], "kfold-5")
targets["wrist"].class_counts().to_frame("windows").T

# %% [markdown]
# ## 3 · Choosing the UBM, on a fixed split
#
# Choices first, on a quick fixed split rather than full cross-validation: a fifth of the pool's subjects are held
# out, and mHealth's last three subjects are its test set. Two measures:
#
# * the **held-out log-likelihood** per window: how well the UBM describes the movements of people it never saw.
#   It compares mixtures *on the same features* (more components, other covariances); between feature sets it
#   compares densities of different variables, so it says little.
# * **macro F1 on mHealth** when each activity is registered to the UBM (the mean over the three sites).
#
# Each UBM here is fitted on 100,000 windows. A plain random draw would be mostly wrist and thigh windows, the largest
# pools; ``fit(..., groups=site)`` spreads the draw evenly over the sites instead (all of a site's windows if it has
# fewer than its share).

# %%
rng = np.random.default_rng(0)
subjects = np.unique(subject_of)
held_out = np.isin(subject_of, rng.choice(subjects, len(subjects) // 5, replace=False))
fit_rows = np.flatnonzero(~held_out)
held_rows = np.sort(rng.choice(np.flatnonzero(held_out), 20_000, replace=False))
mh_subjects = sorted(np.unique(targets["wrist"].subjects), key=lambda s: int(s.split(":")[1]))
mh_test = {site: np.isin(T.subjects, mh_subjects[-3:]) for site, T in targets.items()}

draw = even_shares(np.bincount(np.unique(site_of[fit_rows], return_inverse=True)[1]), 100_000)
pd.DataFrame(
    {
        "in the pool": pd.Series(site_of[fit_rows]).value_counts(),
        "in the draw": dict(zip(np.unique(site_of), draw, strict=True)),
    }
).T  # fmt: skip


# %%
def fixed_split_f1(stats: dict[str, np.ndarray], k: int) -> float:
    """Macro F1 on mHealth's last three subjects, each activity registered on the others; mean over the sites."""
    scores = []
    for site, T in targets.items():
        test = mh_test[site]
        model = MAPClassifier(k).fit(stats[site][~test], T.y[~test])
        scores.append(f1_score(T.y[test], model.predict(stats[site][test]), average="macro"))
    return float(np.mean(scores))


def one(kind: str, **params: object) -> FeatureSet:
    return FeatureSet(extractors=[Extractor(kind=kind, params=params)])


FRONT_ENDS = {
    "hand_crafted": "hand_crafted",
    "spectral, Hann taper": one("spectral", taper="hann", n_bands=8),
    "spectral, no taper": one("spectral", taper="boxcar", n_bands=8),
    "cepstral, Hann taper": one("cepstral", taper="hann"),
}
rows, fitted = [], {}
for name, front in FRONT_ENDS.items():
    start = time.perf_counter()
    ubm = UBMFeatures(front, n_components=64, dims=24, fs=25, max_frames=100_000)
    ubm.fit(X_pool[fit_rows], groups=site_of[fit_rows])
    fitted[name] = ubm
    stats = {site: ubm.transform(T.X) for site, T in targets.items()}
    rows.append({"feature set": name, "features": len(ubm.mean_), "fit (s)": time.perf_counter() - start,
                 "held-out log-likelihood": ubm.score_samples(X_pool[held_rows]).mean(),
                 "macro F1, mHealth": fixed_split_f1(stats, 64)})  # fmt: skip
pd.DataFrame(rows).set_index("feature set").round(3)

# %% [markdown]
# ``hand_crafted`` is clearly the best description to build the UBM on (0.86 macro F1 against 0.74 to 0.76). The
# spectral and cepstral families describe how a window *moves* but remove its mean, and with it the direction of
# gravity, which is what tells lying, sitting and standing apart. Their tapers make no difference here: Hann or none,
# 0.758 either way (a wider comparison, with Hamming and Blackman tapers and 2.56 s windows too, found no taper
# better than another). The held-out log-likelihoods cannot be compared across these rows: they are densities of
# different features.
#
# How many components, and diagonal or full covariances? On the chosen features (projected once), mixtures of 1 to
# 256 components, by doubling:

# %%
front = fitted["hand_crafted"]
balanced = np.concatenate([
    rng.choice(np.flatnonzero(site_of[fit_rows] == s), n, replace=False)
    for s, n in zip(np.unique(site_of), draw, strict=True)
])  # fmt: skip
Z_fit = front.project(X_pool[fit_rows[balanced]])
Z_held = front.project(X_pool[held_rows])
Z_mh = {site: front.project(T.X) for site, T in targets.items()}
rows = []
for cov, sizes in [("diag", [1, 2, 4, 8, 16, 32, 64, 128, 256]), ("full", [1, 2, 4, 8, 16, 32, 64])]:
    for k in sizes:
        start = time.perf_counter()
        gmm = GaussianMixture(k, covariance_type=cov, reg_covar=1e-3, max_iter=200, random_state=0).fit(Z_fit)
        stats = {}
        for site, Z in Z_mh.items():
            N, F = ubm_statistics(gmm, Z)
            stats[site] = np.concatenate([N, F.reshape(len(F), -1)], axis=1)
        rows.append({"covariance": cov, "components": k, "fit (s)": time.perf_counter() - start,
                     "training windows": gmm.score(Z_fit), "held-out subjects": gmm.score(Z_held),
                     "mHealth (never seen)": np.mean([gmm.score(Z) for Z in Z_mh.values()]),
                     "macro F1, mHealth": fixed_split_f1(stats, k)})  # fmt: skip
curve = pd.DataFrame(rows)

fig, (ll_ax, f1_ax) = plt.subplots(1, 2, figsize=(13, 4.2), layout="constrained")
styles = {"training windows": ":", "held-out subjects": "-", "mHealth (never seen)": "--"}
for i, (_, part) in enumerate(curve.groupby("covariance", sort=False)):
    for column, dash in styles.items():
        ll_ax.plot(part["components"], part[column], dash, color=SERIES[i], marker="o", markersize=4, linewidth=2)
    f1_ax.plot(part["components"], part["macro F1, mHealth"], color=SERIES[i], marker="o", linewidth=2)
handles = [
    Line2D([], [], color=SERIES[i], linewidth=2, label=f"{cov} covariances") for i, cov in enumerate(["diag", "full"])
]
handles += [Line2D([], [], color=INK_SECONDARY, linestyle=dash, label=column) for column, dash in styles.items()]
for ax in (ll_ax, f1_ax):
    ax.set_xscale("log", base=2)
    ax.set_xlabel("components (log2 scale)")
    style_axes(ax, grid="y")
ll_ax.set_ylabel("mean log-likelihood per window")
f1_ax.set_ylabel("macro F1, mHealth (fixed split)")
pad = legend_above(ll_ax, handles, ncols=3)
title(ll_ax, "how well the UBM describes windows", pad=pad)
title(f1_ax, "how well registering activities to it classifies them", pad=pad)
plt.show()
curve.pivot_table(
    index="components", columns="covariance", values=["held-out subjects", "macro F1, mHealth", "fit (s)"]
).round(3)

# %% [markdown]
# * **The likelihood of new people** (solid lines) keeps rising with more components, up to 256, and full
#   covariances describe the windows better than diagonal ones at every size: the features are correlated.
# * **mHealth, which no UBM saw** (dashed), gains little past 16 to 32 diagonal components, and full covariances
#   start to fit the pool's own datasets rather than movement in general from 32 on. Part of what a large UBM learns
#   is the particular devices and people of the pool.
# * **Macro F1 on the fixed split** stays between 0.84 and 0.89 at every size: three test subjects are too few to tell
#   the sizes apart, which is why the comparisons below use five folds.
#
# We keep diagonal covariances (full ones take five to seven times longer to fit, for no clear gain on mHealth) and 128
# components: registration alone would do as well with 32, but the per-component log-likelihoods used as features in
# section 6 gain from the detail (0.888 macro F1 with 128 against 0.883 with 64, in a five-fold comparison outside
# this notebook).
#
# ## 4 · The UBM, on all the data
#
# The chosen UBM, fitted on every window of every site (``max_frames=None``): the profile.

# %%
K, COVARIANCE = 128, "diag"
start = time.perf_counter()
ubm = UBMFeatures("hand_crafted", n_components=K, dims=24, fs=25, covariance_type=COVARIANCE, max_frames=None)
ubm.fit(X_pool)
print(f"fitted on {len(X_pool):,} windows in {time.perf_counter() - start:.0f} s")

# %% [markdown]
# ## 5 · A profile for each site
#
# ``ubm.specialise(windows)`` adapts the UBM to every site in turn by one MAP step on all of that site's windows,
# without labels. The colours show how much more (blue) or less (orange) each site's model weighs each component
# than the UBM does: each site uses its own part of the profile.

# %%
site_models = {site: ubm.specialise(X_pool[site_of == site]) for site in SITES}
ratio = np.log2(np.stack([site_models[s].gmm_.weights_ for s in SITES]) / ubm.gmm_.weights_)
favourite = ratio.argmax(axis=0)  # the site that weighs each component most, relative to the UBM
order = np.lexsort((-ratio.max(axis=0), favourite))
diverging = LinearSegmentedColormap.from_list("ratio", [SERIES[1], "#f2f2f2", SERIES[0]])
fig, ax = plt.subplots(figsize=(13, 4.4), layout="constrained")
image = ax.imshow(np.clip(ratio[:, order], -4, 4), cmap=diverging, vmin=-4, vmax=4, aspect="auto")
ax.set_yticks(range(len(SITES)), SITES)
ax.set_xlabel(f"UBM component (of {K}), grouped by the site that weighs it most")
fig.colorbar(image, ax=ax, label="log2(site weight / UBM weight)", shrink=0.9)
title(ax, "each site's model leans on components of its own")
plt.show()

# %% [markdown]
# Does the site's model describe mHealth's windows at that site better than the UBM? The mean log-likelihood per
# window (higher is better) of mHealth's last three subjects, the test set of section 3. The last row specialises the
# site's model further, without labels, to mHealth's other seven subjects.

# %%
rows = {}
for site, T in targets.items():
    test = mh_test[site]
    rows[site] = {
        "UBM": ubm.score_samples(T.X[test]).mean(),
        "the site's model (other datasets)": site_models[site].score_samples(T.X[test]).mean(),
        "... specialised to mHealth's other subjects": site_models[site]
        .specialise(T.X[~test])
        .score_samples(T.X[test])
        .mean(),
    }
pd.DataFrame(rows).round(2)

# %% [markdown]
# The UBM was never told where a sensor was worn, yet each site's model moves weight onto a block of components of
# its own (the blue blocks) and away from the rest. The profile has a region for each site.
#
# For mHealth's people, though, the site's model is no better than the UBM. It is a little better at the ankle
# (1.1 nats per window), worse at the chest (1.6) and at the wrist (0.8). A site of the same name is not the same in
# every dataset: the sensor's exact place, its orientation and the device differ. Specialising to mHealth's *other*
# subjects, without labels, gains another 7 to 14 nats per window on these held-out people, far more than the site does:
# what sets mHealth apart is its devices and protocol more than the body site.
#
# ## 6 · What the UBM is for
#
# ### Classifying activities
#
# Each activity registered by one MAP step, five folds by subject, at each site, starting from:
#
# * the **UBM** itself;
# * the **site's model**;
# * the site's model **specialised to the fold's training windows** of mHealth (no labels): the people and the
#   sensor of the target. ``hd.fit_features`` does it fold by fold; the small class below is the extractor it fits.
#
# The reference is a random forest on the same ``hand_crafted`` features.


# %%
class Specialised(TransformerMixin, BaseEstimator):
    """A fitted UBM, specialised without labels to the windows this is fitted on (one MAP step)."""

    def __init__(self, ubm: UBMFeatures | None = None, relevance: float = 16.0) -> None:
        self.ubm = ubm
        self.relevance = relevance

    def __sklearn_clone__(self) -> "Specialised":  # fit_features clones it per fold: keep the fitted UBM
        return Specialised(self.ubm, self.relevance)

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "Specialised":
        self.model_ = self.ubm.specialise(X, self.relevance)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return self.model_.transform(X)


forest = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=0)
results, stats = {}, {}
for site, T in targets.items():
    stats[site] = site_models[site].transform(T.X)
    results[site] = {
        "hand_crafted + forest": hd.fit_evaluate(T, forest, features="hand_crafted", strategy=folds, cache=cache),
        "MAP from the UBM": hd.fit_evaluate(T, MAPClassifier(K), features=ubm.transform(T.X), strategy=folds),
        "MAP from the site's model": hd.fit_evaluate(T, MAPClassifier(K), features=stats[site], strategy=folds),
        "MAP from the site's model, specialised to mHealth": hd.fit_evaluate(
            T, MAPClassifier(K), features=hd.fit_features(T, Specialised(site_models[site]), folds)
        ),
    }
macro = pd.DataFrame(
    {site: {m: r.summary().loc["f1_macro", "mean"] for m, r in res.items()} for site, res in results.items()}
)
macro.assign(mean=macro.mean(axis=1)).round(3)

# %% [markdown]
# ### The UBM as features
#
# The UBM also turns each window into features for any classifier: its **posteriors** (one per component), its
# **log-likelihoods** under every component (``log w_k + log N(x; μ_k, Σ_k)``), or its **supervector** (the window's
# own MAP step: adapted weights and means). Here a logistic regression on each, from the site's model:

# %%
linear = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
outputs = {"posteriors": "posteriors", "log-likelihoods": "log_likelihood", "supervector": "supervector",
           "supervector + log-likelihoods": ("supervector", "log_likelihood")}  # fmt: skip
for site, T in targets.items():
    for label, output in outputs.items():
        features = copy.copy(site_models[site]).set_params(output=output)  # the same model, another output
        results[site][f"logistic regression on {label}"] = hd.fit_evaluate(
            T, linear, features=features.transform(T.X), strategy=folds
        )
macro = pd.DataFrame(
    {site: {m: r.summary().loc["f1_macro", "mean"] for m, r in res.items()} for site, res in results.items()}
)
macro.assign(mean=macro.mean(axis=1)).sort_values("mean", ascending=False).round(3)

# %% [markdown]
# Against the forest, site by site (ten subjects each; the p-values are corrected within each site):

# %%
cols = ["b", "mean_difference", "ci_low", "ci_high", "wins", "losses", "p_adjusted", "significant"]
tables = []
for site, res in results.items():
    table = hd.compare(res, "f1_macro", reference="hand_crafted + forest").table()[cols]
    tables.append(table.assign(site=site).rename(columns={"b": "method"}))
pd.concat(tables).set_index(["site", "method"]).round(3)

# %% [markdown]
# ### With few labels
#
# The UBM and the site's model use no labels, so they should matter most when each activity has few. Each training
# fold keeps only *n* windows per activity (three random draws per fold and site); the UBM and the site's models
# stay as they were. With so few labels, the MAP step uses a low relevance (``r = 1`` rather than 16): each labelled
# window should move the components it falls in.

# %%
budgets = [1, 2, 5, 10, 30, 100]
classes = np.unique(targets["wrist"].y)
rows = []
for site, T in targets.items():
    F_hand, _ = compute_features(T, "hand_crafted", cache)
    S_site = stats[site]
    S_ll = copy.copy(site_models[site]).set_params(output="log_likelihood").transform(T.X)
    for k, test_subjects in enumerate(folds.test):
        test = np.isin(T.subjects, test_subjects)
        train = np.flatnonzero(~test)
        for n in budgets:
            for draw_ in range(3):
                r = np.random.default_rng(1000 * k + 10 * n + draw_)
                pick = np.concatenate([
                    r.choice(train[T.y[train] == c], min(n, int((T.y[train] == c).sum())), replace=False)
                    for c in classes
                ])  # fmt: skip
                predicted = {
                    "MAP from the site's model (r = 1)": MAPClassifier(K, relevance=1.0)
                    .fit(S_site[pick], T.y[pick])
                    .predict(S_site[test]),
                    "logistic regression on log-likelihoods": clone(linear)
                    .set_params(logisticregression__C=1.0)
                    .fit(S_ll[pick], T.y[pick])
                    .predict(S_ll[test]),
                    "hand_crafted + forest": clone(forest)
                    .set_params(n_estimators=100)
                    .fit(F_hand[pick], T.y[pick])
                    .predict(F_hand[test]),
                }
                for method, p in predicted.items():
                    rows.append({"site": site, "method": method, "per activity": n, "fold": k,
                                 "f1": f1_score(T.y[test], p, average="macro")})  # fmt: skip
few = pd.DataFrame(rows).groupby(["method", "per activity"])["f1"].mean().unstack("per activity")

fig, ax = plt.subplots(figsize=(8.5, 4.4), layout="constrained")
for i, (method, row) in enumerate(few.iterrows()):
    ax.plot(row.index, row.to_numpy(), marker="o", color=SERIES[i], linewidth=2, label=method)
ax.set_xscale("log")
ax.set_xticks(budgets, [str(b) for b in budgets])
ax.set_xlabel("labelled training windows per activity (log scale)")
ax.set_ylabel("macro F1, held-out subjects (mean of 3 sites)")
pad = legend_above(ax, ncols=2)
style_axes(ax, grid="y")
title(ax, "mHealth: classifying with few labels", pad=pad)
plt.show()
few.round(3)

# %% [markdown]
# What the results say, on mHealth:
#
# * **Registering activities** (MAP) reaches 0.86 macro F1, from the UBM or from the site's model alike, against 0.90
#   for the forest. Specialising to the target's unlabelled training windows first does not help (0.85, and 0.81 at
#   the wrist): it moves the components onto mHealth's windows, but that gain in likelihood does not separate the
#   activities any better.
# * **As features**, the per-component log-likelihoods do best: 0.891 with a logistic regression, within 0.01 of the
#   forest, and ahead of it at the ankle (0.913 against 0.874). No UBM method differs significantly from the forest
#   at any site, except the posteriors, which are worse: with 128 components, most windows sit almost wholly in one,
#   so their posteriors say little more than *which*. The log-likelihoods keep how far a window is from *every*
#   component.
# * **With few labels**, the forest still wins at every budget (0.63 macro F1 with one window per activity, 0.86 with
#   five). The log-likelihoods come second, 0.01 to 0.06 behind, and MAP third. The unlabelled profile does not make
#   up for labels here: ``hand_crafted`` features already separate mHealth's scripted activities well, so a forest
#   needs few examples. (Outside this notebook, a smaller UBM did better with few labels: MAP from 16 components came
#   within 0.03 of the forest at one window per activity.)
#
# So the UBM is a profile of movement learned without labels across 13 body sites and many datasets. It tells
# sites apart, measures how far a new dataset is from the pool, and its log-likelihoods are good general-purpose
# features. On mHealth it does not beat a random forest on the features it is built on.
#
# ## Using it
#
# ```python
# from har_datasets.features import UBMFeatures
# from har_datasets.models import MAPClassifier
#
# ubm = UBMFeatures("hand_crafted", n_components=128, fs=25, max_frames=None).fit(pool_X)  # the profile, no labels
# wrist = ubm.specialise(pool_X[site == "wrist"])                                        # a site's model, no labels
# hd.fit_evaluate(target, MAPClassifier(128), features=wrist.transform(target.X))        # register the activities
#
# loglik = wrist.set_params(output="log_likelihood").transform(target.X)
# hd.fit_evaluate(target, any_classifier, features=loglik)                              # the UBM as features
# ```
#
# **How many features?** That is fixed by the UBM, not by the windows it is specialised to: ``n_components`` (*K*)
# and ``dims`` (*d*, the principal components of the feature set kept before the mixture; 24 here). The
# ``"statistics"`` and ``"supervector"`` outputs have *K* + *K·d* columns (3,200 here), ``"posteriors"`` and
# ``"log_likelihood"`` have *K* (128). ``specialise`` is one MAP-EM step by default: one E step under the current
# model, then means and weights pulled towards the data by *N* / (*N* + ``relevance``), with *N* the frames a
# component took. ``n_iter`` runs more steps (the UBM stays the prior) and ``relevance`` sets how far a step goes.
#
# Other options: ``covariance_type`` (``"diag"``, ``"full"``, ...), ``frame=`` (seconds: describe each window
# as a bag of short frames, as speech does), ``fit(..., groups=)`` (spread the sample over groups),
# ``MAPClassifier(adapt_weights=False)`` (means only) and ``priors=True`` (add the activities' frequencies to the
# scores).
