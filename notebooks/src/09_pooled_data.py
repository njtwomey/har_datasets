# %% [markdown]
# # 09 · Pooling datasets: learning from all of them
#
# Each dataset in the catalogue is small by machine-learning standards: tens of subjects and a few hours of
# labelled data. Together they hold far more, and much of it is **unlabelled** (between activities, before and
# after protocols). A learned representation (notebook 06) needs no labels to be fitted, so it can learn from all
# of it.
#
# A `Pool` does for many datasets what a `Flow` does for one. Every member is brought into a **common space**
# (the same body site, sensor, sampling rate and label vocabulary), passed through the same steps and windowed the
# same way. The windows are stacked, with subjects renamed `<dataset>:<subject>` so they stay distinct.
#
# This notebook:
#
# 1. pools every downloaded dataset that has a **wrist accelerometer**;
# 2. **pre-trains** the sparse-coding and autoencoder features of notebook 06 on the pool, then evaluates them
#    on one dataset. The evaluation stays subject-independent: fold *k*'s representation never sees fold *k*'s
#    test subjects, from any dataset;
# 3. trains on all datasets but one and tests on the one left out (**leave one dataset out**), to measure how
#    well activity recognition transfers between datasets.

# %%
import time
import warnings

warnings.filterwarnings("ignore")  # keep the tutorial output readable (set before importing the libraries)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import har_datasets as hd
from har_datasets import viz
from har_datasets.features import SparseCodingFeatures
from har_datasets.flows import Pool, Window
from har_datasets.features import ConvAutoencoderFeatures
from har_datasets.viz.style import MUTED, SERIES, legend_above, style_axes, title

pd.set_option("display.precision", 3)
plt.rcParams["figure.dpi"] = 100
cache = hd.Cache(models=True)

# %% [markdown]
# ## The pool
#
# Wrist accelerometers at 25 Hz (several datasets record at 20 to 30 Hz), in 2.56 s windows with 50 % overlap,
# **keeping unlabelled windows** (label `""`). Labels are mapped to the coarse vocabulary so that datasets use the
# same activity names. `datasets="all"` takes every downloaded dataset with a wrist accelerometer and notes the
# ones it skips.

# %%
pool = Pool(
    description="Wrist accelerometers of every dataset, 25 Hz, 2.56 s windows",
    sites=["wrist"],
    modalities=["acc"],
    fs=25,
    window=Window(size=2.56, step=1.28, keep_unlabelled=True),
)
t0 = time.perf_counter()
P = pool(cache=cache)
print(f"{P} in {time.perf_counter() - t0:.0f} s; {P.X.nbytes / 2**20:.0f} MB")

# %%
members = pd.Series([s.split(":")[0] for s in P.subjects], name="dataset")
composition = (
    pd.DataFrame({"dataset": members, "subject": P.subjects, "labelled": P.y != ""})
    .groupby("dataset")
    .agg(subjects=("subject", "nunique"), windows=("labelled", "size"), labelled=("labelled", "mean"))
)
composition["hours"] = composition["windows"] * 1.28 / 3600
composition.sort_values("hours", ascending=False)

# %%
order = composition.sort_values("hours").index
fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
lab = composition.loc[order, "hours"] * composition.loc[order, "labelled"]
ax.barh(order, lab, color=SERIES[0], height=0.6, label="labelled")
ax.barh(order, composition.loc[order, "hours"] - lab, left=lab, color=MUTED, height=0.6, label="unlabelled")
ax.set_xlabel("hours of recording")
ax.set_xlim(0, composition["hours"].max() * 1.05)
pad = legend_above(ax)
style_axes(ax, grid="x")
title(ax, f"The pool: {composition['hours'].sum():.0f} hours from {len(composition)} datasets", pad=pad)
plt.show()

# %% [markdown]
# ## Pre-training on the pool
#
# The target is `mhealth`, in the pool's layout: `pool.member("mhealth")` gives its windows, with the pool's
# subject names. Only about a quarter of `mhealth`'s wrist windows are labelled, about 5,400 of them.
#
# `hd.fit_features(target, extractor, folds, pretrain=P)` fits fold *k*'s extractor, **without labels**, on the
# whole pool minus fold *k*'s test subjects. Those are matched exactly, because pool subjects carry their
# dataset's name. Fold *k*'s extractor therefore learns from the other nine datasets, the unlabelled
# `mhealth` windows and the training subjects' windows, but nothing of the subjects it is evaluated on.

# %%
target = pool.member("mhealth", cache=cache).labelled()
folds = hd.Folds.make(target, "kfold-5")
print(target, "| test subjects per fold:", folds.test)
target.class_counts().to_frame("windows").T

# %%
learner = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
sparse = SparseCodingFeatures(n_atoms=64, patch=0.64, stride=0.32, fs=25, max_iter=10, random_state=0)
autoencoder = ConvAutoencoderFeatures(code=64, epochs=10, fs=25, random_state=0)

results, fit_seconds = {}, {}
results["hand-crafted"] = hd.fit_evaluate(target, learner, features="hand_crafted", strategy=folds, cache=cache)
for name, extractor, kwargs in [
    ("sparse coding", sparse, {}),
    ("sparse coding, pool", clone(sparse).set_params(max_patches=200_000), {"pretrain": P}),
    ("autoencoder", autoencoder, {}),
    ("autoencoder, pool", clone(autoencoder).set_params(epochs=3), {"pretrain": P}),
]:
    learned = hd.fit_features(target, extractor, folds, cache=cache, **kwargs)
    fit_seconds[name] = sum(learned.fit_seconds.values())
    results[name] = hd.fit_evaluate(target, learner, features=learned)
pd.DataFrame({
    name: {**r.summary()["mean"][["f1_macro", "accuracy"]], "fit seconds": fit_seconds.get(name, 0.0)}
    for name, r in results.items()
}).T  # fmt: skip

# %% [markdown]
# The pool versions sample more patches (sparse coding) and take fewer passes over the much larger data
# (autoencoder): a pass over the pool is about 90 times longer than a pass over `mhealth`'s labelled windows.
#
# **Pre-training on the pool does not help here.** Both learned representations trail the hand-crafted features
# by a wide margin, as in notebook 06. Pre-training on 160 hours of other people's data leaves their macro F1
# slightly *lower* than fitting on `mhealth`'s own training windows. Each fold holds two test subjects, so there are
# ten paired subjects to test this on:

# %%
c = hd.compare(results, "f1_macro")
c.table()[["a", "b", "mean_difference", "ci_low", "ci_high", "wins", "losses", "p_adjusted", "significant"]]

# %%
fig, axes = plt.subplots(1, 2, figsize=(15, 4.6), layout="constrained", width_ratios=[1.1, 1])
viz.plot_paired(c, ax=axes[0])
viz.plot_critical_difference(c, ax=axes[1])
plt.show()

# %% [markdown]
# Hand-crafted features beat every learned representation for all ten subjects. Between the learned ones,
# nothing is significant: ten subjects are few, and the per-subject lines cross.
#
# ### Why more data did not help
#
# Units and sampling rates were harmonised, but sensor **orientation** was not. The mean of each axis over a
# window is mostly gravity, so its average shows how each dataset's devices sat on the wrist:

# %%
down = P.X.mean(axis=2)  # per window, m/s^2
gravity = pd.DataFrame(down, columns=[f"mean {c.axis}" for c in P.channels]).assign(norm=np.linalg.norm(down, axis=1))
gravity.groupby(members.to_numpy()).mean()

# %% [markdown]
# Gravity has about the same size everywhere (9.2 to 10.2 m/s²), so the units agree. Its direction does not: the
# average of `x` runs from about -4.5 to +4.3 m/s² across datasets. Watches are worn on different wrists and
# devices are mounted and oriented differently, with different axis conventions. A representation learned from the
# pool spends its capacity on these differences, which say nothing about the activity. Remedies to try include
# orientation-invariant inputs (the magnitude, which costs accuracy within a dataset: notebook 08), aligning axes
# per dataset, and training with random rotations.
#
# ## Leave one dataset out
#
# With labels, a pool asks a different question: does a model trained on **other** datasets recognise the
# activities of a new one? Strategy `"lodo"` makes one fold per dataset, holding all of its subjects out.
#
# Datasets label different activities, so the comparison needs a shared label set. Here it is four everyday
# activities, on the datasets that have at least three of them. The others' windows of other activities become
# unlabelled and are dropped.

# %%
EVERYDAY = ["lying", "sitting", "standing", "walking"]
labelled_classes = (
    pd.DataFrame({"dataset": members, "y": P.y})[lambda d: d["y"].isin(EVERYDAY)].groupby("dataset")["y"].nunique()
)
chosen = sorted(labelled_classes[labelled_classes >= 3].index)
everyday = pool.model_copy(update={"datasets": chosen, "classes": EVERYDAY})
E = everyday(cache=cache).labelled()
print(E, chosen)

# %%
lodo = hd.fit_evaluate(E, learner, features="hand_crafted", strategy="lodo", cache=cache)
within = {}
for name in chosen:
    w = E[np.char.startswith(E.subjects.astype(str), f"{name}:")]
    strategy = "kfold-5" if len(np.unique(w.subjects)) >= 5 else "loso"  # opportunity has four subjects
    within[name] = hd.fit_evaluate(w, learner, features="hand_crafted", strategy=strategy, cache=cache)
held_out = {f.test_subjects[0].split(":")[0]: f.report.overall.f1.macro for f in lodo.report.folds}
gap = pd.DataFrame({
    "within the dataset (other subjects)": {n: r.report.across_folds["f1_macro"].mean for n, r in within.items()},
    "from the other datasets (lodo)": held_out,
})  # fmt: skip
gap["gap"] = gap.iloc[:, 1] - gap.iloc[:, 0]
gap.sort_values("gap")

# %%
fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
g = gap.sort_values("within the dataset (other subjects)")
ys = np.arange(len(g))
ax.hlines(ys, g.iloc[:, 1], g.iloc[:, 0], color=MUTED, linewidth=2)
ax.scatter(g.iloc[:, 0], ys, s=64, color=SERIES[0], zorder=3, label="trained on the same dataset (other subjects)")
ax.scatter(g.iloc[:, 1], ys, s=64, color=SERIES[1], zorder=3, label="trained on the other datasets")
ax.set_yticks(ys, g.index)
ax.set_xlabel("macro F1: lying, sitting, standing, walking (wrist accelerometer)")
pad = legend_above(ax, ncols=1)
style_axes(ax, grid="x")
title(ax, "Within-dataset vs cross-dataset performance", pad=pad)
plt.show()

# %% [markdown]
# Even with the same sensor site, the same sampling rate and a shared set of four activities, models transfer between
# datasets much worse than between subjects of one dataset: macro F1 falls by up to 0.46, and is at most 0.66 from
# the other datasets. The orientation differences above are part of it. Devices, protocols and how each team
# labelled activities also differ. Three datasets have no lying (`hang_time_har`, `hhar_watch` and
# `wisdm19`): a model trained on the others predicts it for some of their windows, and since macro F1 averages over
# every class that is true or predicted, lying then counts with an F1 of 0. Cross-dataset scores are the honest
# measure of how a model would fare on data from a new study.
#
# ## Summary
#
# * `Pool` harmonises and windows many datasets at once. Subjects stay distinct (`<dataset>:<subject>`), and
#   each member is cached on its own.
# * `fit_features(..., pretrain=pool)` learns representations from all of it, unlabelled windows included,
#   while every fold's test subjects stay unseen.
# * `strategy="lodo"` measures transfer to a dataset never seen in training.
# * Harmonising units, rates and labels is not enough. Here sensor orientation differs between datasets, and both
#   pre-training on the pool and cross-dataset transfer suffer for it.
