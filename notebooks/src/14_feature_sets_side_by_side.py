# %% [markdown]
# # 14 · Every feature set, side by side: how each one divides the classes
#
# Notebooks 03 and 13 introduce the feature families one at a time. This notebook takes one dataset and puts every
# feature set through the same picture, a **parallel coordinates plot** of the ten features of that set that best
# separate the main activity classes. Each feature is a vertical axis; each class is drawn as the line through its
# medians, over a band holding the middle half of its windows. Where the bands of two classes do not overlap on an
# axis, that feature tells them apart; where every band overlaps, it does not.
#
# How the plot is made (`viz.plot_parallel`, choosing with `viz.separating_features`):
#
# * **one scale for every feature**: each value becomes its rank among all windows, from 0 (the lowest) to 1 (the
#   highest), so units and heavy tails do not matter;
# * **the ten most separating features**, by their ANOVA F statistic (how far apart the class means are, against the
#   spread within the classes), most separating first, skipping a feature whose rank correlation with one already
#   chosen is above 0.9 (the same statistic on the next axis of a sensor, say), so the ten are not near-copies;
# * **a score** for each set: the macro F1 of a small forest on the ten features with the highest F, chosen inside each
#   training fold so the test subjects never pick them (five folds by subject).
#
# Change `DATASET` to look at another prepared dataset; the flow keeps its accelerometers and gyroscopes and maps its
# activities to the coarse groups, the main classes every dataset shares.

# %%
import os
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")  # keep the tutorial output readable (set before importing the libraries)

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import make_pipeline

import har_datasets as hd
from har_datasets import viz
from har_datasets.features import PRESETS, compute_features
from har_datasets.flows import Flow, Relabel, Resample, Select, Window
from har_datasets.viz.style import INK_SECONDARY, SERIES, style_axes, title

# The default data location (./.data_caches) is relative to the working directory: run from the repo root.
while not Path("pyproject.toml").exists() and Path.cwd() != Path.cwd().parent:
    os.chdir("..")

pd.set_option("display.precision", 3)
plt.rcParams["figure.dpi"] = 100
cache = hd.Cache()

DATASET = "uci_har"

# %% [markdown]
# ## The windows
#
# Accelerometer and gyroscope at 50 Hz, 2.56 s windows every 1.28 s, every activity mapped to its coarse group
# (`Relabel(mapping="coarse")`). For UCI-HAR that merges the six postural transitions into one `transition` class.

# %%
flow = Flow(
    steps=[Select(modalities=["acc", "acc_body", "gyro"]), Resample(fs=50), Relabel(mapping="coarse")],
    window=Window(size=2.56, step=1.28),
)
ds = hd.load(DATASET)
windows = flow(ds, cache=cache)
folds = hd.Folds.make(ds, "kfold-5")
print(windows)
print("channels:", ", ".join(windows.channel_names))
windows.class_counts().to_frame("windows").T

# %% [markdown]
# ## The feature sets
#
# Every preset: the three that combine families, then one per family. `show` computes a set (or takes it from the
# cache), draws its parallel plot and scores its ten best features.

# %%
model = make_pipeline(
    SelectKBest(f_classif, k=10),
    ExtraTreesClassifier(n_estimators=100, min_samples_leaf=2, n_jobs=-1, random_state=0),
)
scores: dict[str, dict[str, float]] = {}


def show(name: str) -> None:
    start = time.perf_counter()
    F, names = compute_features(windows, name, cache)
    seconds = time.perf_counter() - start
    f1 = hd.fit_evaluate(windows, model, features=name, strategy=folds, cache=cache).summary()["mean"]["f1_macro"]
    scores[name] = {"features": F.shape[1], "macro F1 of the 10 best": f1}
    _, ax = plt.subplots(figsize=(13, 4.4), layout="constrained")
    heading = f"{name}: the 10 most separating of {F.shape[1]} features · macro F1 {f1:.2f} with the 10 best"
    viz.plot_parallel(F, names, windows.y, classes=windows.classes, lines=20, heading=heading, ax=ax)
    plt.show()
    print(f"{name}: {F.shape[1]} features, computed (or read from the cache) in {seconds:.1f} s")


COMBINED = ["hand_crafted", "comprehensive", "nonlinear"]
CLASSIC = ["statistical", "temporal", "norms", "peaks", "spectral", "filterbank", "cepstral", "wavelet", "emd",
           "autoregressive", "autocorrelation", "correlation"]  # fmt: skip
NONLINEAR = ["complexity", "waveform", "poincare", "entropy", "fluctuation", "symbolic", "recurrence"]
REPRESENTATIONS = ["ecdf", "raw"]
assert set(COMBINED + CLASSIC + NONLINEAR + REPRESENTATIONS) == set(PRESETS)  # every preset, once

# %% [markdown]
# ## 1 · The combined presets
#
# `hand_crafted` (statistics, crossings, spectrum, autoregression, autocorrelation, correlation), `comprehensive`
# (every classic family but EMD) and `nonlinear` (the measures of heart-rate, EEG and vibration analysis).

# %%
for name in COMBINED:
    show(name)

# %% [markdown]
# ## 2 · The classic families
#
# Distribution statistics, time-domain counts, norms, peaks, spectra, filter banks and cepstra, wavelets, empirical
# mode decomposition, autoregressive models, autocorrelation and the correlation between channels.

# %%
for name in CLASSIC:
    show(name)

# %% [markdown]
# ## 3 · The nonlinear families
#
# Complexity, waveform shape, Poincaré plots, entropies, fluctuation scaling, symbolic dynamics and recurrence
# (notebook 13 shows what each of them measures).

# %%
for name in NONLINEAR:
    show(name)

# %% [markdown]
# ## 4 · Representations
#
# `ecdf` describes each channel by its quantiles and `raw` is the samples themselves; neither summarises the window,
# so their "features" are a quantile, or a sample at one moment of the window, of one channel. Raw samples of one
# channel at different moments are much alike, so `raw`'s ten tend to be one channel ten times over: where the
# window sits, not how it moves.

# %%
for name in REPRESENTATIONS:
    show(name)

# %% [markdown]
# ## How well each set divides the classes
#
# The scores of every set side by side: the macro F1 of the same small model on the ten best features of each set.

# %%
table = pd.DataFrame(scores).T.sort_values("macro F1 of the 10 best")
_, ax = plt.subplots(figsize=(8, 0.28 * len(table) + 1), layout="constrained")
ax.barh(table.index, table["macro F1 of the 10 best"], color=SERIES[0], height=0.6)
for y, (f1, n) in enumerate(zip(table["macro F1 of the 10 best"], table["features"], strict=True)):
    ax.text(f1 + 0.005, y, f"{f1:.2f}  ({int(n)} features)", va="center", fontsize="x-small", color=INK_SECONDARY)
ax.set_xlim(0, 1.12)
ax.set_xlabel("macro F1, 5 folds by subject, the 10 features with the highest F (chosen in each training fold)")
style_axes(ax, grid="x")
title(ax, f"{DATASET}: how well the ten best features of each set divide the {len(windows.classes)} classes")
plt.show()
table.sort_values("macro F1 of the 10 best", ascending=False)
