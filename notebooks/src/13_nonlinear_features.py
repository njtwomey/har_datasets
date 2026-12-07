# %% [markdown]
# # 13 · Nonlinear features: Poincaré plots, entropy, recurrence and more
#
# The classic HAR features (notebook 03) describe a window by its distribution and its spectrum. Other fields that
# study body signals measure other things. Heart-rate variability looks at how each beat follows the last, EEG
# analysis at how predictable and how complex a signal is, and vibration analysis at how impulsive it is. Those
# measures work on any signal, and `har_datasets` has them as six families (plus `complexity`, from notebook 03):
#
# | family | what it measures | from |
# |---|---|---|
# | `waveform` | crest, impulse, shape, clearance factors; L-moments; Teager-Kaiser energy | vibration, speech, EMG |
# | `poincare` | a sample against one a lag later: SD1, SD2, their ratio, Guzik's and Porta's asymmetry | heart rate |
# | `entropy` | sample, approximate, fuzzy, multiscale, dispersion, SVD; statistical complexity | heart rate, EEG |
# | `fluctuation` | detrended fluctuation analysis (short and long α), the Hurst exponent | heart rate, gait |
# | `symbolic` | Porta's symbolic patterns, Lempel-Ziv complexity, fragmentation | heart rate, EEG |
# | `recurrence` | recurrence quantification: determinism, laminarity, line lengths | nonlinear dynamics |
#
# The `nonlinear` preset has all of them. This notebook:
#
# 1. shows what each measure says about textbook signals;
# 2. draws Poincaré plots of three activities;
# 3. draws recurrence plots of the same windows;
# 4. measures what each family costs;
# 5. ranks the nonlinear features of UCI-HAR by how well they separate the activities;
# 6. tests whether they add anything to `hand_crafted`, on five datasets, paired by subject;
# 7. shows how to tune them and use them on any array.

# %%
import os
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")  # keep the tutorial output readable (set before importing the libraries)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Ellipse
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif
from threadpoolctl import threadpool_limits

import har_datasets as hd
from har_datasets import viz
from har_datasets.features import PRESETS, Extractor, FeatureSet, compute_features, make_features
from har_datasets.features.poincare import poincare
from har_datasets.features.recurrence import recurrence_matrix, recurrence_quantification
from har_datasets.flows import Flow, Resample, Select, Window, get_flow
from har_datasets.viz.style import INK, INK_SECONDARY, SERIES, SURFACE, class_styles, style_axes, title

# The default data location (./.data_caches) is relative to the working directory: run from the repo root.
while not Path("pyproject.toml").exists() and Path.cwd() != Path.cwd().parent:
    os.chdir("..")

pd.set_option("display.precision", 3)
plt.rcParams["figure.dpi"] = 100
cache = hd.Cache()

# %% [markdown]
# ## 1 · What each measure says about textbook signals
#
# Six signals of 256 samples at 50 Hz: a sine, white noise, a random walk, the chaotic logistic map, sharp clicks
# (like footfalls) and a sawtooth that creeps up and drops at once.

# %%
fs, n = 50, 256
t = np.arange(n) / fs
rng = np.random.default_rng(0)
logistic = np.empty(n)
logistic[0] = 0.3
for i in range(1, n):
    logistic[i] = 4 * logistic[i - 1] * (1 - logistic[i - 1])
signals = {
    "sine (2 Hz)": np.sin(2 * np.pi * 2 * t) + 0.05 * rng.standard_normal(n),
    "white noise": rng.standard_normal(n),
    "random walk": rng.standard_normal(n).cumsum(),
    "chaos (logistic map)": logistic,
    "clicks (2 per s)": ((t % 0.5) < 0.04) * 1.0 + 0.05 * rng.standard_normal(n),
    "sawtooth (slow rise, fast fall)": (t * 2) % 1 + 0.02 * rng.standard_normal(n),
}
fig, axes = plt.subplots(2, 3, figsize=(12, 4), sharex=True, layout="constrained")
for ax, (name, x) in zip(axes.flat, signals.items(), strict=True):
    ax.plot(t[:100], x[:100], color=SERIES[0], linewidth=1.2)
    ax.set_yticks([])
    style_axes(ax, grid=None)
    title(ax, name)
for ax in axes[1]:
    ax.set_xlabel("time (s)")
plt.show()

# %%
X = np.stack(list(signals.values()))[:, None, :]
union = make_features("nonlinear", fs=fs, channel_names=["x"]).fit(X)
measures = pd.DataFrame(
    union.transform(X), index=list(signals), columns=[c.split("__")[-1] for c in union.get_feature_names_out()]
)
shown = ["sample_entropy", "permutation_entropy", "statistical_complexity", "lempel_ziv", "dfa_alpha1",
         "hurst_exponent", "determinism", "sd_ratio_0.1s", "porta_index_0.1s", "guzik_index_0.1s", "crest_factor",
         "pattern_0v"]  # fmt: skip
measures[shown].T

# %% [markdown]
# Reading down the columns:
#
# * **Regularity.** Sample entropy is low for the sine and the sawtooth (a template that matches keeps matching) and
#   high for noise; Lempel-Ziv complexity is near 1 for noise, chaos and the clicks' noisy baseline. Recurrence
#   **determinism** (the share of recurrences on diagonal lines) is near 1 for the sine: its trajectory runs alongside
#   itself every cycle.
# * **Structure is not randomness.** Permutation entropy is high for both noise and chaos, but **statistical
#   complexity** separates them: the logistic map never makes some ordinal patterns, while noise makes them all evenly,
#   so noise scores near 0 (the sine and the sawtooth score highest).
# * **Scaling.** DFA α1 is about 0.5 for noise, 1.5 for the random walk and higher still for the smooth sine. The
#   Hurst exponent also puts noise at 0.5 and the walk well above it, but it ranks the sine below the walk: rescaled
#   range saturates on a bounded, periodic signal, where DFA's short boxes see only the smooth trend.
# * **Time asymmetry.** Only the sawtooth is far from 0.5 on **Porta's** and **Guzik's** indices: few of its steps
#   fall, and those few carry most of the squared change. A signal that looks the same played backwards scores 0.5.
# * **Impulsiveness.** The **crest factor** (peak over RMS) is highest for noise and the clicks, lowest for the logistic
#   map and the sine (√2 for a pure sine; this one's noise lifts its peaks a little, to 1.6).
# * **Symbols.** Porta's **0V** share (words of three samples with no change after coarsening the range to six
#   levels) is high for slow signals (the clicks' long flat baseline, the random walk) and low for noise and chaos.
#
# ## 2 · Poincaré plots of three activities
#
# A Poincaré plot puts each sample against the one a lag later. Heart-rate analysis summarises the cloud with
# **SD1**, its spread across the identity line (how much the signal changes within the lag), and **SD2**, its spread
# along it (how much it varies overall). Here: UCI-HAR's vertical acceleration (`waist.acc.x`) in one window each of
# walking, walking upstairs and sitting, at a lag of 0.1 s, with the SD1/SD2 ellipse.

# %%
windows = get_flow("coarse")(hd.load("uci_har"), cache=cache)
styles = class_styles(windows.classes)
channel = windows.channel_names.index("waist.acc.x")
lag = round(0.1 * windows.fs)


def example(activity: str, subject: str = "1") -> int:
    """The middle one of a subject's windows that hold only this activity."""
    idx = np.flatnonzero((windows.y == activity) & (windows.subjects == subject) & (windows.purity == 1))
    return int(idx[len(idx) // 2])


chosen = {a: example(a) for a in ["walking", "stairs_up", "sitting"]}
fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), layout="constrained")
for ax, (activity, k) in zip(axes, chosen.items(), strict=True):
    x = windows.X[k, channel].astype(np.float64)
    before, after = x[:-lag], x[lag:]
    sd1, sd2, ratio, guzik, porta = poincare(x, lag)
    colour = styles[activity].colour
    ax.plot(before, after, color=colour, linewidth=0.6, alpha=0.5)
    ax.scatter(before, after, s=10, color=colour, linewidths=0, zorder=3)
    lo, hi = min(before.min(), after.min()), max(before.max(), after.max())
    ax.plot([lo, hi], [lo, hi], color=INK_SECONDARY, linewidth=1, linestyle="--")
    centre = (before.mean(), after.mean())
    ax.add_patch(Ellipse(centre, 2 * sd2, 2 * sd1, angle=45, fill=False, edgecolor=INK, linewidth=1.5, zorder=4))
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x[t] (m/s²)")
    ax.set_ylabel("x[t + 0.1 s] (m/s²)")
    style_axes(ax, grid="both")
    title(ax, f"{activity}: SD1 {sd1:.2f}, SD2 {sd2:.2f}, SD1/SD2 {ratio:.2f}")
plt.show()

# %% [markdown]
# Walking and climbing stairs draw loops, one per step. At a lag of 0.1 s, a good part of a step, walking's cloud is
# as wide across the identity line as along it (SD1/SD2 about 1): the acceleration changes as much within the lag as
# it varies overall. Climbing stairs is slower, so its cloud lies more along the line (SD1/SD2 0.79). Sitting barely
# moves; its cloud is a small knot of quantised sensor noise (note the axes), so SD1/SD2 is near 1, as for white
# noise. The scale tells the activities apart more than the shape does: SD1 is 2 m/s² for walking and 0.03 m/s² for
# sitting. The ellipse is drawn as heart-rate analysis draws it: its semi-axes are SD2 along the
# identity line and SD1 across it.
#
# ## 3 · Recurrence plots of the same windows
#
# A recurrence plot marks every pair of moments `(i, j)` at which the trajectory (here 3 samples 0.1 s apart) comes
# back near where it was. The radius is set per window so that 10% of the pairs recur, which makes quiet and busy
# windows comparable. Periodic motion draws long diagonal lines: the trajectory runs alongside an earlier stretch
# of itself. The share of recurrences on such lines is the **determinism**; vertical lines (staying in one state)
# give the **laminarity**.

# %%
fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), layout="constrained")
for ax, (activity, k) in zip(axes, chosen.items(), strict=True):
    x = windows.X[k, channel][None].astype(np.float64)
    R, radius = recurrence_matrix(x, dimension=3, delay=lag, rate=0.1)
    stats = recurrence_quantification(x, 3, lag, 0.1, 2)[0]
    cmap = ListedColormap([SURFACE, styles[activity].colour])
    extent = (0, R.shape[1] / windows.fs, R.shape[1] / windows.fs, 0)
    ax.imshow(R[0], cmap=cmap, interpolation="nearest", extent=extent)
    ax.set_xlabel("time i (s)")
    ax.set_ylabel("time j (s)")
    title(ax, f"{activity}: determinism {stats[1]:.2f}, laminarity {stats[2]:.2f}")
plt.show()

# %% [markdown]
# The stairs window is striped with long diagonals about half a second apart, one per step: the trajectory repeats
# itself, and its determinism is the highest (0.84). This walking window is less regular, with recurrences in blobs
# as well as lines (0.66). Sitting is noise around a constant, a scatter of short marks with no structure, so its
# determinism is the lowest (0.28).
#
# ## 4 · What each family costs
#
# Most families are as fast as the classic ones, a few hundredths of a second per 1,000 windows. Entropy and
# recurrence compare every pair of samples (or templates) in a window, so they cost `T²` per window and channel:
# about 5 s and 2 s per 1,000 windows, a hundred times more. Time per 1,000 windows of UCI-HAR (6 channels × 128
# samples) on one core; `compute_features` runs batches on every core, and a `Cache` keeps the result.

# %%
sample = windows.X[:500]
costs = {}
with threadpool_limits(1):
    for kind in ["statistical", "spectral", "complexity", "waveform", "poincare", "entropy", "fluctuation", "symbolic",
                 "recurrence"]:  # fmt: skip
        f = make_features(kind, fs=windows.fs, channel_names=windows.channel_names).fit(sample[:2])
        start = time.perf_counter()
        F = f.transform(sample)
        costs[kind] = {"columns": F.shape[1], "s per 1000 windows": (time.perf_counter() - start) * 2}
pd.DataFrame(costs).T

# %% [markdown]
# ## 5 · Which nonlinear features separate the activities?
#
# The whole `nonlinear` preset on UCI-HAR, ranked by the ANOVA F statistic (how far apart the class means are, against
# the spread within each class), as notebook 03 ranks the classic features:

# %%
F, names = compute_features(windows, "nonlinear", cache)
f_score, _ = f_classif(F, windows.y)
ranking = pd.Series(np.nan_to_num(f_score), index=names).sort_values(ascending=False)
print(f"{F.shape[1]} nonlinear features for {F.shape[0]} windows")
top = ranking.head(15)[::-1]
fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
ax.barh(top.index, top.values, color=SERIES[0], height=0.6)
ax.set_xlabel("ANOVA F statistic (higher = class means further apart)")
style_axes(ax, grid="x")
title(ax, "The 15 highest-ranked nonlinear features")
plt.show()

# %% [markdown]
# Poincaré SD1 and SD2 and the L-scale lead the ranking. All three measure **how much** the signal moves (SD1 is the
# standard deviation of the change over the lag, divided by √2; the L-scale is a robust spread), so they separate
# still postures from walking as the classic standard deviation does. Fragmentation, Higuchi's dimension, the
# statistical complexity and recurrence measure the **form** of the movement; they rank lower here but carry
# what the spread measures do not.
#
# The best feature of each of four families, class by class:

# %%
best = ranking.groupby(ranking.index.str.split("__").str[0]).idxmax()
picks = [best[f] for f in ["poincare", "entropy", "recurrence", "waveform"]]
order = ["lying", "sitting", "standing", "walking", "stairs_up", "stairs_down", "transition"]
fig, axes = plt.subplots(2, 2, figsize=(12, 6.5), layout="constrained")
for ax, feature in zip(axes.flat, picks, strict=True):
    viz.plot_feature_by_class(F, names, windows.y, feature, classes=order, ax=ax)
plt.show()

# %% [markdown]
# The parallel plot of notebook 14 shows the ten most separating nonlinear features at once:

# %%
viz.plot_parallel(F, names, windows.y, classes=windows.classes, heading="nonlinear: the 10 most separating features")
plt.show()

# %% [markdown]
# ## 6 · Do they add anything to `hand_crafted`?
#
# Five datasets, accelerometer only at 50 Hz in 2.56 s windows (the benchmark's `acc_only` pattern), a random forest,
# five folds by subject. Three feature sets: `hand_crafted`, `nonlinear` and the two together.

# %%
acc_only = Flow(steps=[Select(modalities=["acc", "acc_body"]), Resample(fs=50)], window=Window(size=2.56, step=1.28))
both = FeatureSet(extractors=[*PRESETS["hand_crafted"].extractors, *PRESETS["nonlinear"].extractors])
SETS = {"hand_crafted": "hand_crafted", "nonlinear": "nonlinear", "hand_crafted + nonlinear": both}
DATASETS = ["uci_har", "mhealth", "pamap2", "dsads", "wisdm19"]
forest = RandomForestClassifier(n_estimators=100, min_samples_leaf=2, n_jobs=-1, random_state=0)
by_dataset = {}
for name in DATASETS:
    ds = hd.load(name)
    folds = hd.Folds.make(ds, "kfold-5")
    w = acc_only(ds, cache=cache)
    by_dataset[name] = {
        label: hd.fit_evaluate(w, forest, features=spec, strategy=folds, cache=cache) for label, spec in SETS.items()
    }
f1 = {name: {label: r.summary()["mean"]["f1_macro"] for label, r in rs.items()} for name, rs in by_dataset.items()}
pd.DataFrame(f1).T.style.format("{:.3f}").highlight_max(axis=1, props="font-weight: bold")

# %% [markdown]
# Per dataset, each subject is a block: does adding the nonlinear families help *this* person? Paired tests against
# `hand_crafted` (notebook 08 explains the columns):

# %%
cols = ["a", "b", "n", "mean_difference", "ci_low", "ci_high", "wins", "losses", "p_value", "p_adjusted"]
pd.concat({name: hd.compare(rs, "f1_macro", reference="hand_crafted").table()[cols] for name, rs in by_dataset.items()})

# %% [markdown]
# And every subject of the five datasets as one set of blocks:

# %%
pooled = hd.compare(by_dataset, "f1_macro", unit="subject", reference="hand_crafted")
fig, axes = plt.subplots(1, 2, figsize=(14, 4.2), layout="constrained")
viz.plot_paired(pooled, ax=axes[0])
viz.plot_differences(pooled, ax=axes[1])
plt.show()
pooled.table()[cols]

# %% [markdown]
# **On their own, the nonlinear families are weaker** than `hand_crafted`: by 0.06 to 0.09 macro F1 per subject on
# UCI-HAR, mHealth and PAMAP2 (significant on each), with no significant difference on DSADS (where the forest on
# `nonlinear` scores a little higher) or WISDM-19.
#
# **Added to `hand_crafted`, they help a little.** Over the 108 subjects of the five datasets the combined set gains
# 0.010 macro F1 on average (95% CI 0.005 to 0.014), and 70 subjects gain against 34 who lose. The gain is
# significant on PAMAP2 (0.018) and WISDM-19 (0.015), the datasets with the most activities, and zero on mHealth
# (already at 0.97) and UCI-HAR. So they complement the classic features rather than replace them, and the entropy
# and recurrence families cost the most for it: compute them once and keep them in a `Cache`.
#
# ## 7 · Tuning them, and using them on any array
#
# Every family takes parameters, and a `FeatureSet` mixes them with the classic ones. For example, Poincaré plots at
# a short and a stride-length lag, two entropies with a tighter tolerance, and DFA only:

# %%
mine = FeatureSet(
    extractors=[
        *PRESETS["hand_crafted"].extractors,
        Extractor(kind="poincare", params={"lags": [0.02, 0.5]}),
        Extractor(kind="entropy", params={"features": ["sample_entropy", "dispersion_entropy"], "tolerance": 0.15}),
        Extractor(kind="fluctuation", params={"features": ["dfa_alpha1", "dfa_alpha2"]}),
    ]
)
F_mine, names_mine = compute_features(windows, mine, cache)
pd.Series([n.split("__")[0] for n in names_mine]).value_counts().to_frame("columns").T

# %% [markdown]
# The measures are also plain functions of arrays (the last axis is time), for signals that are not windows:

# %%
from har_datasets.features.entropy import sample_entropy
from har_datasets.features.fluctuation import dfa_alpha
from har_datasets.features.symbolic import lempel_ziv

walk = rng.standard_normal((3, 1000)).cumsum(axis=1)
pd.DataFrame(
    {
        "sample entropy": sample_entropy(walk),
        "DFA α (boxes of 4 to 64)": dfa_alpha(walk, range(4, 65)),
        "Lempel-Ziv": lempel_ziv(walk),
    }
)
