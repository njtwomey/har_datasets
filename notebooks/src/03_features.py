# %% [markdown]
# # 03 · Features
#
# Most classic HAR models do not look at raw samples. They look at a **feature vector** per window: means,
# spreads, dominant frequencies, correlations between axes, and so on. In `har_datasets` every feature
# extractor is a scikit-learn transformer that maps windows `(n, channels, time)` to a matrix
# `(n, features)` with readable column names. Extractors only look at one window at a time (they learn
# nothing from the data), so features can be computed once and reused by every model and every fold.

# %%
import os
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")  # keep the tutorial output readable (set before importing the libraries)

import matplotlib.pyplot as plt
import pandas as pd

import har_datasets as hd
from har_datasets import viz  # plotting helpers (the `viz` extra: matplotlib)

# The default data location (./.data_caches) is relative to the working directory: run from the repo root.
while not Path("pyproject.toml").exists() and Path.cwd() != Path.cwd().parent:
    os.chdir("..")

pd.set_option("display.precision", 3)
plt.rcParams["figure.dpi"] = 100

# %% [markdown]
# We use UCI-HAR with the `coarse` flow: accelerometer and gyroscope at 50 Hz, 2.56 s windows every 1.28 s,
# and the six postural transitions merged into one `transition` class.

# %%
from har_datasets.features import (
    PRESETS,
    Extractor,
    FeatureSet,
    StatisticalFeatures,
    compute_features,
    make_features,
)
from har_datasets.flows import get_flow
from har_datasets.viz.style import SERIES

windows = get_flow("coarse")(hd.load("uci_har"))
print(windows)
windows.class_counts().to_frame("windows").T

# %% [markdown]
# ## One extractor
#
# `StatisticalFeatures` computes distribution statistics of every channel. Give it the channel names and the
# output columns are named `<channel>__<feature>`.

# %%
stats = StatisticalFeatures(channel_names=windows.channel_names)
F_stats = stats.fit_transform(windows.X[:5])
print(F_stats.shape)
pd.DataFrame(F_stats, columns=stats.get_feature_names_out()).iloc[:, :8]

# %% [markdown]
# ## Presets
#
# A preset is a named `FeatureSet`: a list of extractors whose outputs are put side by side. `hand_crafted`
# is a fast, strong default. `comprehensive` has the classic families, except the slow EMD and the `ecdf` and
# `raw` representations. `nonlinear` has the measures of heart-rate, EEG and vibration analysis (notebook 13).
# There is also one preset per family.

# %%
pd.DataFrame(
    {"extractors": ", ".join(e.kind for e in spec.extractors)} for spec in PRESETS.values()
).set_axis(list(PRESETS)).rename_axis("preset")

# %% [markdown]
# `make_features(name, fs, channel_names)` builds a preset as a scikit-learn `FeatureUnion`, ready to put
# in a `Pipeline`. A `FeatureSet` is the same thing written as data, for your own combinations:

# %%
union = make_features("hand_crafted", fs=windows.fs, channel_names=windows.channel_names)
print(type(union).__name__, [name for name, _ in union.transformer_list])
mine = FeatureSet(
    extractors=[Extractor(kind="statistical"), Extractor(kind="wavelet", params={"wavelet": "db4", "level": 3})]
)
print(mine.model_dump_json())

# %% [markdown]
# ## Compute features for every window
#
# `compute_features(windows, preset)` builds the extractors with the right sampling rate and channel names and
# returns the matrix and its column names. (Pass a `Cache` to keep the result on disk; see notebook 02.)

# %%
import time

start = time.perf_counter()
F, names = compute_features(windows, "hand_crafted")
print(f"{F.shape[0]} windows × {F.shape[1]} features in {time.perf_counter() - start:.1f} s")
features = pd.DataFrame(F, columns=names)
features.iloc[:3, ::40]

# %% [markdown]
# Column names read `<extractor>__<channel>__<feature>`, so it is easy to count or select by family:

# %%
family = pd.Series([n.split("__")[0] for n in names]).value_counts().sort_values()
fig, ax = plt.subplots(figsize=(7, 2.8), layout="constrained")
ax.barh(family.index, family.values, color=SERIES[0], height=0.6)
ax.set_xlabel("number of features")
ax.set_title("hand_crafted features by extractor (6 channels)", loc="left")
viz.style_axes(ax, grid="x")
plt.show()

# %% [markdown]
# ## What separates the activities?
#
# A quick way to rank features is a one-way ANOVA F-test: how much the class means differ compared with the
# spread within each class. It only looks at one feature at a time, but it is a useful first look.

# %%
from sklearn.feature_selection import f_classif

f_score, _ = f_classif(F, windows.y)
ranking = pd.Series(f_score, index=names).sort_values(ascending=False)
top = ranking.head(12)[::-1]
fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
ax.barh(top.index, top.values, color=SERIES[0], height=0.6)
ax.set_xlabel("ANOVA F statistic (higher = class means further apart)")
ax.set_title("The 12 highest-ranked hand_crafted features", loc="left")
viz.style_axes(ax, grid="x")
plt.show()

# %% [markdown]
# `viz.plot_feature_by_class` shows one feature's distribution per class. Four easy-to-read ones:
#
# * **mean of acc.x**: the phone's x axis points up when upright, so this separates lying from the rest;
# * **mean of acc.y**: a small tilt of the phone tells sitting from standing;
# * **standard deviation of acc.x**: how much the body moves (static postures vs walking and stairs);
# * **dominant frequency of acc.x**: the step rate while walking (for still postures there is no rhythm, so
#   the "dominant" frequency is just noise and spreads widely).

# %%
chosen = {
    "statistical__waist.acc.x__mean": "m/s²",
    "statistical__waist.acc.y__mean": "m/s²",
    "statistical__waist.acc.x__std": "m/s²",
    "spectral__waist.acc.x__dominant_freq": "Hz",
}
order = ["lying", "sitting", "standing", "walking", "stairs_up", "stairs_down", "transition"]

fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), layout="constrained")
for ax, (feature, unit) in zip(axes.flat, chosen.items(), strict=True):
    viz.plot_feature_by_class(F, names, windows.y, feature, classes=order, ax=ax)
    ax.set_xlabel(unit)
plt.show()

# %% [markdown]
# ## Frequency content over time: the spectrogram
#
# Spectral features summarise the spectrum of each window. A **spectrogram** (short-time Fourier transform, STFT)
# shows the spectra themselves: a short window slides along a session, and each of its positions becomes one column
# of the picture, with colour for power. Here is the first session (subject 1) from start to end: still postures and
# the transitions between them, then walking and stairs.
#
# The accelerometer is first **high-passed** at 0.5 Hz to remove gravity, which would otherwise swamp the lowest
# frequencies. The magnitude is added *before* the high-pass: the length of a zero-centred vector would fold every
# oscillation into twice its frequency. Frequencies are on a **logarithmic** axis, so every doubling gets the same
# height. Most of the movement lies below 5 Hz, which a linear axis would squeeze into its bottom fifth.

# %%
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from scipy.signal import spectrogram

from har_datasets.flows import AddMagnitude, Highpass, Relabel, Select
from har_datasets.viz.style import sequential_cmap, title

SESSION = 0
acc = hd.load("uci_har")
for step in [Relabel(mapping="coarse"), Select(modalities=["acc"]), AddMagnitude(modalities=["acc"]),
             Highpass(cutoff=0.5)]:  # fmt: skip
    acc = step(acc)
print(acc.channel_names)

segment = round(5.12 * acc.fs)  # 5.12 s windows (0.2 Hz apart in frequency), moved along by 0.32 s
freqs, times, power = spectrogram(acc.sessions[SESSION].data.T, fs=acc.fs, nperseg=segment, noverlap=segment - 16)
shown = freqs >= 0.5  # from the high-pass cutoff up
db = 10 * np.log10(power[:, shown] + 1e-12)  # power spectral density in dB, one panel per channel
loudest = np.percentile(db, 99.5)  # one colour scale for all four panels, 40 dB deep

fig, axes = plt.subplots(5, 1, figsize=(11, 10), sharex=True, height_ratios=[3, 3, 3, 3, 0.7], layout="constrained")
for ax, channel, panel in zip(axes, acc.channel_names, db, strict=False):
    image = ax.pcolormesh(times, freqs[shown], panel, shading="nearest", cmap=sequential_cmap(), vmin=loudest - 40,
                          vmax=loudest, rasterized=True)  # fmt: skip
    ax.set_yscale("log")
    ax.set_ylim(0.5, acc.fs / 2)
    ax.yaxis.set_major_locator(FixedLocator([0.5, 1, 2, 5, 10, 20]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylabel("Hz")
    viz.style_axes(ax, grid=None)
    title(ax, f"{channel} (magnitude)" if channel.endswith(".norm") else channel)
fig.colorbar(image, ax=axes[:4], shrink=0.6, label="power spectral density (dB)")
viz.plot_labels(acc, SESSION, ax=axes[4])
axes[4].set_xlabel("time (s)")
fig.suptitle("Spectrogram of the waist accelerometer, subject 1, high-passed at 0.5 Hz", x=0.01, ha="left")
plt.show()

# %% [markdown]
# What to look for:
#
# * **Still postures** are almost empty: with gravity removed, little is left. The short bursts between them are
#   the transitions (sitting down, lying down, getting up).
# * **Walking and stairs** show a band at the **step rate**, about 1.8 Hz (a little slower going upstairs), with
#   its harmonics above it. On the log axis the harmonics crowd together towards the top.
# * `z` also has power at **half** the step rate, about 0.9 Hz: the **stride**, a sway that repeats every two
#   steps, once per leg.
# * The **magnitude** looks like `x`: the step rate and its harmonics, without `z`'s stride band. Gravity dominates
#   the vector's length, so the magnitude mostly follows the acceleration along gravity, and a sideways sway barely
#   changes it. It is independent of how the phone is oriented, but it does not keep everything.
#
# Each window's spectral features (`dominant_freq`, `centroid`, `entropy`, ...) summarise one column of this
# picture. The `filterbank` extractor measures power in **log-spaced** bands, for the same reason as the axis
# here. One difference: the features use 2.56 s windows, which resolve only 0.39 Hz, coarse at the bottom of a log
# axis; the picture uses 5.12 s windows to show the low frequencies more sharply.

# %% [markdown]
# ## All features at once: a 2D PCA view
#
# Principal component analysis finds the two directions along which the (standardised) features vary most.
# `viz.plot_embedding` plots every window (a random 5000 of them) on those two axes. With seven classes,
# colours would be hard to tell apart in one scatter, so there is one panel per activity: that activity in blue
# over all the others in grey.

# %%
viz.plot_embedding(F, windows.y, method="pca", classes=order)
plt.show()

# %% [markdown]
# Static postures and movement fall in clearly different regions. Within each, some activities overlap (sitting
# and standing; the three walking activities), which is where a classifier has to work harder. Transitions
# sit in between, as you would expect from windows that are part posture, part movement.
#
# **Next:** [04_predictions](04_predictions.ipynb) trains and evaluates classifiers on these features.
