# %% [markdown]
# # 04a · Ways of evaluating
#
# Notebook 04 went through everything one evaluation measures. This notebook changes the **question**, each time
# with the same call to `fit_evaluate`:
#
# 1. **which split**: leave one subject out, k-fold by subject, the dataset's official split, a hold-out, or your
#    own folds;
# 2. **what goes wrong without subjects**: a split by window that puts the same people in training and test;
# 3. **tuning**: choosing hyper-parameters inside every training fold, by subject;
# 4. **another dataset**: training on one dataset and testing on another.
#
# Whatever the question, the answer is the same complete report (49 metrics, per class, per fold, per subject,
# calibration, segments, provenance), so the answers can be compared on any of them.

# %%
import os
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")  # keep the tutorial output readable (set before importing the libraries)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import har_datasets as hd
from har_datasets import viz
from har_datasets.flows import AddMagnitude, Flow, Relabel, Resample, Select, VerticalHorizontal, Window, get_flow
from har_datasets.viz.style import INK, SERIES, legend_above, style_axes, title

# The default data location (./.data_caches) is relative to the working directory: run from the repo root.
while not Path("pyproject.toml").exists() and Path.cwd() != Path.cwd().parent:
    os.chdir("..")

pd.set_option("display.precision", 3)
plt.rcParams["figure.dpi"] = 100

ds = hd.load("uci_har")
cache = hd.Cache()  # on disk: windows and features are computed once, across notebooks
windows = get_flow("coarse")(ds, cache=cache)
logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
windows

# %% [markdown]
# ## 1 · Which split?
#
# `strategy` says who is tested on, and every option keeps people apart (no subject is in both training and test):
#
# * `"loso"`: leave one subject out, one fold per person (30 here). The most training data per fold, and a score
#   for every person.
# * `"kfold-5"`: subjects shuffled (with a fixed seed) into five groups.
# * `"predefined"`: the split the dataset's authors published, here 21 training and 9 test subjects. One fold, so
#   no spread, but comparable with published results.
# * `"holdout"`: a random 30 % of the subjects held out once.
# * A `Folds` object (made once and reused, notebook 04) or any list of `(train, test)` index arrays.

# %%
print("official test subjects:", ", ".join(ds.info.splits["default"]))
STRATEGIES = {"leave one subject out": "loso", "5-fold by subject": "kfold-5", "official split": "predefined",
              "hold-out (30 %)": "holdout"}  # fmt: skip
by_strategy, seconds = {}, {}
for name, strategy in STRATEGIES.items():
    start = time.perf_counter()
    by_strategy[name] = hd.fit_evaluate(windows, logreg, features="hand_crafted", strategy=strategy, cache=cache)
    seconds[name] = time.perf_counter() - start

pd.DataFrame({
    name: {
        "folds": len(r.report.folds),
        "test subjects per fold": np.mean([len(f.test_subjects) for f in r.report.folds]),
        **{stat: getattr(r.report.across_folds["f1_macro"], stat) for stat in ["mean", "std", "min", "max"]},
        "pooled": r.pooled()["f1_macro"],
        "seconds": seconds[name],
    }
    for name, r in by_strategy.items()
}).T.rename_axis("macro F1")  # fmt: skip

# %%
fig, ax = plt.subplots(figsize=(9, 3.8), layout="constrained")
rng = np.random.default_rng(0)
for k, (name, r) in enumerate(by_strategy.items()):
    scores = r.folds["f1_macro"].to_numpy()
    jitter = rng.uniform(-0.12, 0.12, len(scores)) if len(scores) > 1 else np.zeros(1)
    ax.scatter(k + jitter, scores, s=30, color=SERIES[0], alpha=0.8, zorder=3, label="a fold" if k == 0 else None)
    ax.scatter(k + 0.3, r.pooled()["f1_macro"], s=70, marker="D", color=INK, zorder=4,
               label="all predictions pooled" if k == 0 else None)  # fmt: skip
ax.set_xticks(range(len(by_strategy)), list(by_strategy))
ax.set_ylabel("macro F1")
pad = legend_above(ax)
style_axes(ax)
title(ax, "The same model under four strategies", pad=pad)
plt.show()

# %% [markdown]
# The official split gives a single number with no idea of its uncertainty. Leave-one-subject-out gives one score
# per person, from about 0.73 to 0.99. The official split's score is one draw from that spread: a different choice of
# nine test subjects could have given a quite different number. The two strategies that test every subject once
# pool to almost the same score (0.942 for both).
#
# ## 2 · What goes wrong without subjects
#
# Windows overlap by half, and consecutive windows of one person look alike. Split the **windows** at random,
# ignoring whose they are, and every test window has near-copies in training, from the same person and the same
# minute. `strategy` accepts any list of `(train, test)` index arrays, so this mistake is easy to make. The report
# shows it, though, because it records every fold's training and test subjects:

# %%
by_window = list(KFold(5, shuffle=True, random_state=0).split(windows.X))
leaky = hd.fit_evaluate(windows, logreg, features="hand_crafted", strategy=by_window, cache=cache)
fold = leaky.report.folds[0]
print("fold 0: subjects in both training and test:", len(set(fold.train_subjects) & set(fold.test_subjects)), "of 30")

METRICS = ["accuracy", "f1_macro", "cohen_kappa", "log_loss", "ece"]
pd.DataFrame({
    "5 folds by subject": by_strategy["5-fold by subject"].summary()["mean"],
    "5 folds by window (leaky)": leaky.summary()["mean"],
}).loc[METRICS]  # fmt: skip

# %% [markdown]
# Every metric looks better with the leaky split, and every bit of that gain is the model recognising people it has
# already seen, which it cannot do for a new person. Splitting by subject is the default for that reason.
#
# ## 3 · Tuning inside the folds
#
# `grid_search=` tunes hyper-parameters in every training fold, with an inner split **by subject** (three inner
# folds by default; `n_iter` for a random search instead, `scoring` for the metric that chooses). The outer test
# subjects never take part in the choice, so the score stays honest. The report records each fold's choice and its
# inner score:

# %%
folds = hd.Folds.make(ds, "kfold-5")
start = time.perf_counter()
tuned = hd.fit_evaluate(windows, logreg, features="hand_crafted", strategy=folds, cache=cache,
                        grid_search={"logisticregression__C": [0.001, 0.01, 0.1, 1.0, 10.0]})  # fmt: skip
print(f"{time.perf_counter() - start:.0f} s for 5 outer folds x 5 values x 3 inner folds")
tuned.folds[["fold", "test_subjects", "best_params", "best_inner_score", "f1_macro", "fit_seconds"]]

# %% [markdown]
# Is tuning worth it? Compare it with the default `C = 1` on the same folds, per subject:

# %%
default = hd.fit_evaluate(windows, logreg, features="hand_crafted", strategy=folds, cache=cache)
hd.compare({"tuned C": tuned, "C = 1": default}).table()[
    ["a", "b", "mean_difference", "ci_low", "ci_high", "wins", "losses", "p_value"]
]

# %% [markdown]
# A small gain: 0.003 macro F1 on average, better for 20 of the 30 subjects and worse for 9, with a confidence
# interval that only just excludes zero. Every fold chose a smaller `C` (0.01 or 0.1, stronger regularisation)
# than the default.
#
# ## 4 · Another dataset
#
# HHAR also has a smartphone at the waist recording accelerometer and gyroscope at 50 Hz. Does a model trained on
# UCI-HAR work there? `hd.fit_evaluate_transfer(train, test, model)` trains on all of one set of windows and tests on
# all of another. The two datasets share five activities. Two flows keep those, with the same rate and windows:
#
# * the accelerometer and gyroscope **as recorded**, x, y and z;
# * **orientation-free** channels (notebook 02a): acceleration along and across gravity (`VerticalHorizontal`) and
#   the gyroscope's magnitude, which do not depend on how the phone is held.
#
# For reference, each flow is also evaluated within HHAR, by subject.

# %%
SHARED = ["sitting", "stairs_down", "stairs_up", "standing", "walking"]
common = [Select(modalities=["acc", "gyro"]), Resample(fs=50)]
FLOWS = {
    "as recorded": Flow(steps=[*common, Relabel(classes=SHARED)], window=Window(size=2.56, step=1.28)),
    "orientation-free": Flow(
        steps=[*common, VerticalHorizontal(keep=False), AddMagnitude(modalities=["gyro"]),
               Select(axes=["vertical", "horizontal", "norm"]), Relabel(classes=SHARED)],
        window=Window(size=2.56, step=1.28),
    ),
}  # fmt: skip
hhar_ds = hd.load("hhar")
data, within, transfer = {}, {}, {}
for name, flow in FLOWS.items():
    data[name] = {"UCI-HAR": flow(ds, cache=cache), "HHAR": flow(hhar_ds, cache=cache)}
    uci, hhar = data[name]["UCI-HAR"], data[name]["HHAR"]
    within[name] = hd.fit_evaluate(hhar, logreg, features="hand_crafted", strategy="kfold-5", cache=cache)
    transfer[name] = hd.fit_evaluate_transfer(uci, hhar, logreg, features="hand_crafted")
    print(f"{name}: {', '.join(data[name]['HHAR'].channel_names)}")

pd.concat({
    name: pd.DataFrame({"within HHAR": within[name].summary()["mean"],
                        "from UCI-HAR": transfer[name].summary()["mean"]})
    for name in FLOWS
}, axis=1).loc[METRICS]  # fmt: skip

# %% [markdown]
# Trained on the recorded axes, the UCI-HAR model is useless on HHAR. It predicts almost every window as one
# activity:

# %%
transfer["as recorded"].predictions["y_pred"].value_counts().to_frame("predicted windows")

# %% [markdown]
# The units agree (both in m/s² and rad/s); the phones do not. Averaged over all windows, the accelerometer
# measures mostly gravity, and gravity falls on different axes in the two datasets:

# %%
recorded = data["as recorded"]
pd.DataFrame({name: w.X[:, :3].mean(axis=(0, 2)) for name, w in recorded.items()},
             index=recorded["HHAR"].channel_names[:3]).T.rename_axis("mean (m/s²)")  # fmt: skip

# %% [markdown]
# In UCI-HAR gravity is on `x`, in HHAR on `z`. Everything the model learnt from the direction of gravity, posture
# above all, points the wrong way in HHAR, so the scaled features of almost every HHAR window look like sitting.
# Orientation-free channels lift the transfer from a macro F1 of 0.08 to 0.61. They cost a little within HHAR (0.86 to
# 0.82): without the direction of gravity, sitting and standing look alike, and sitting is also the class that
# transfers worst. Per class:

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 3.4), layout="constrained")
for ax, name in zip(axes, FLOWS, strict=True):
    viz.plot_class_delta(within[name], transfer[name], metric="f1", labels=("within HHAR", "from UCI-HAR"), ax=ax)
    ax.set_title(name, loc="left", fontweight="bold")
plt.show()

# %% [markdown]
# The report of a transfer is the same as any other, with one fold whose training and test sets come from different
# datasets, so every metric of notebook 04 is available. With many datasets, a `Pool` and `strategy="lodo"`
# (notebook 09) hold out each dataset in turn.
#
# ## More ways, elsewhere
#
# * **Learned features**, fitted once per training fold and reused by every model: `hd.fit_features` (notebook 06).
# * **Sequence models**: `fit_evaluate` passes each window's recording and time to any model that takes them
#   (notebook 07).
# * **Statistical comparison** of models, flows or settings, on one dataset or many: `hd.compare` (notebook 08).
# * **Pools** of many datasets, pre-training and leave one dataset out (notebook 09).
#
# ## Summary
#
# | question | how |
# | --- | --- |
# | How well does it work for a new person? | `strategy="loso"` or `"kfold-5"` (by subject) |
# | How does it compare with published numbers? | `strategy="predefined"` |
# | The same people for every experiment? | `hd.Folds.make(ds, ...)`, passed as `strategy` |
# | My own split? | a list of `(train, test)` index arrays: check `report.folds[k].train_subjects` |
# | Which hyper-parameters? | `grid_search=` (nested, by subject), `n_iter=`, `scoring=` |
# | Does it work on another dataset? | `hd.fit_evaluate_transfer`, or a `Pool` with `strategy="lodo"` |
# | Is the difference real? | `hd.compare` |
#
# **Next:** [05_multiscale](05_multiscale.ipynb) gives the model several time scales of context at once.
