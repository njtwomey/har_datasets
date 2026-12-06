# %% [markdown]
# # 06 · Learned features: sparse coding and a convolutional autoencoder
#
# The features in notebook 03 are designed by hand: each is a fixed formula, so it learns nothing from the data
# and can be computed once for every window. **Learned features** are different: a representation is fitted
# to windows first (here, without labels), and its outputs become the classifier's features.
#
# That makes the representation **part of the model**, so the rule for fitting a model applies to it too:
#
# * for outer fold *k*, the representation may be fitted on fold *k*'s **training subjects** (the same data the
#   classifier and its hyper-parameters are chosen on), and **never** on fold *k*'s test subjects;
# * a representation fitted for one set of folds is only valid on **exactly those folds**.
#
# `hd.fit_features` fits a learned extractor once per fold, on that fold's training subjects. Passed to
# `fit_evaluate` as `features=`, fold *k*'s extractor is used for fold *k* only. Any number of classifiers can then
# reuse it without refitting, and `fit_evaluate` refuses to use it on other folds.
#
# Two learned extractors are shown, on the same windows as notebook 04:
#
# * **sparse coding**: a dictionary of short movement snippets ("atoms"), with each window described by how
#   much it uses each atom;
# * a **convolutional autoencoder**: a small network that squeezes each window into 64 numbers and rebuilds it.

# %%
import os
import tempfile
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")  # keep the tutorial output readable (set before importing the libraries)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import har_datasets as hd
from har_datasets import viz  # plotting helpers (the `viz` extra: matplotlib)
from har_datasets.viz.style import AXIS, INK_SECONDARY, SERIES, sequential_cmap, style_axes, title

# The default data location (./.data_caches) is relative to the working directory: run from the repo root.
while not Path("pyproject.toml").exists() and Path.cwd() != Path.cwd().parent:
    os.chdir("..")

pd.set_option("display.precision", 3)
plt.rcParams["figure.dpi"] = 100

# %% [markdown]
# ## Windows and fixed folds
#
# The `coarse` flow from notebook 04: waist accelerometer and gyroscope at 50 Hz, in 2.56 s windows, with the six
# postural transitions merged into one class. The folds are made once from the dataset, as in notebook 04, so
# the results below can be set next to its results fold by fold.

# %%
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from har_datasets.features import SparseCodingFeatures
from har_datasets.flows import get_flow

ds = hd.load("uci_har")
w = get_flow("coarse")(ds)
folds = hd.Folds.make(ds, "kfold-5")
print(w)
print("channels:", ", ".join(w.channel_names))

# Fitted extractors and classifiers are stored in a throwaway cache here (hd.Cache(models=True) for real use).
tmp = tempfile.TemporaryDirectory()
cache = hd.Cache(Path(tmp.name) / "cache", models=True)


def logreg():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))

# %% [markdown]
# ## Sparse coding
#
# `SparseCodingFeatures` standardises each channel, cuts 20,000 random 0.5 s patches from the training windows
# (all six channels together, so an atom is a short 3D movement of the waist) and learns a dictionary of 64
# atoms. To describe a window, it slides a 0.5 s patch along it every 0.25 s, approximates each patch by at most
# three atoms (orthogonal matching pursuit) and averages each atom's coefficients over the window. Positive and
# negative coefficients are averaged separately: an atom and its mirror image are different movements, and with
# gravity in the signal the sign often tells postures apart. That gives 128 features.
#
# `hd.fit_features` fits one dictionary per fold, on that fold's training subjects only (`n_jobs` fits the five
# folds in parallel):

# %%
t0 = time.perf_counter()
sc = hd.fit_features(w, SparseCodingFeatures(fs=w.fs), folds, cache=cache, n_jobs=5)
print(sc, f"fitted in {time.perf_counter() - t0:.0f} s")

pd.DataFrame(
    {
        "test subjects": [", ".join(t) for t in folds.test],
        "dictionary fitted on": [f"{len(sc.train_subjects[k])} subjects" for k in sc.extractors],
        "test subjects seen in fitting": [len(set(sc.train_subjects[k]) & set(t)) for k, t in enumerate(folds.test)],
        "fit time (s)": [sc.fit_seconds[k] for k in sc.extractors],
    }
).rename_axis("fold")

# %% [markdown]
# ### What the dictionary learned
#
# Fold 0's dictionary never saw fold 0's test subjects. Its eight most-used atoms (by average use on the
# training windows) are below. Each is 0.5 s of all six channels in standardised units: accelerometer solid,
# gyroscope dashed, one colour per axis.

# %%
d0 = sc.extractor(0)
(_, (train0, test0)), *_ = folds.indexed_splits(w)
F_train0 = d0.transform(w.X[train0])
usage = F_train0[:, : d0.n_atoms] + F_train0[:, d0.n_atoms :]
top = np.argsort(usage.mean(axis=0))[::-1]

t_atom = np.arange(d0.patch_length) / w.fs
fig, axes = plt.subplots(2, 4, figsize=(11, 4.4), sharex=True, sharey=True, layout="constrained")
for ax, k in zip(axes.flat, top[:8], strict=True):
    for c, name in enumerate(w.channel_names):
        axis = "xyz".index(name[-1])
        ax.plot(
            t_atom,
            d0.atoms_[k, c],
            color=SERIES[axis],
            linewidth=1.5,
            linestyle="-" if ".acc." in name else "--",
            label=name.split(".", 1)[1],
        )
    ax.axhline(0, color=AXIS, linewidth=0.8)
    style_axes(ax)
    title(ax, f"atom {k} · used in {100 * (usage[:, k] > 0.05).mean():.0f}% of windows")
for ax in axes[1]:
    ax.set_xlabel("time (s)")
fig.legend(
    *axes.flat[0].get_legend_handles_labels(), loc="outside upper right", ncols=6, frameon=False, fontsize="small"
)
fig.suptitle("Fold 0 dictionary: the eight most-used atoms", x=0.01, ha="left", fontsize="medium")
plt.show()

# %% [markdown]
# The three most-used atoms (0, 2 and 4) are nearly flat: they say which way gravity points relative to the waist,
# that is, the posture. Atoms with shape (63, 5, 3 and 53 here) are movements.
#
# Which atoms each activity uses, measured on fold 0's **test** windows (people the dictionary never saw).
# Each column is scaled to the activity that uses that atom most, for the 24 atoms whose use varies most between
# activities. The flat atoms 0, 2 and 4 separate the postures: lying is the heaviest user of 0 and 2, sitting of 4,
# and standing has its own mix of the three. Walking, the stairs and the transitions spread over many movement atoms.

# %%
F_test0 = d0.transform(w.X[test0])
use_test = F_test0[:, : d0.n_atoms] + F_test0[:, d0.n_atoms :]
y_test0 = w.y[test0]
by_class = pd.DataFrame(use_test).groupby(y_test0).mean()
cols = by_class.std().sort_values(ascending=False).index[:24]
M = by_class[cols] / by_class[cols].max()

fig, ax = plt.subplots(figsize=(10, 3.6), layout="constrained")
image = ax.imshow(M.to_numpy(), cmap=sequential_cmap(), vmin=0, vmax=1, aspect="auto")
ax.set_yticks(range(len(M)), M.index)
ax.set_xticks(range(len(cols)), [str(c) for c in cols], fontsize="small")
ax.set_xlabel("atom")
style_axes(ax, grid=None)
for spine in ax.spines.values():
    spine.set_visible(False)
bar = fig.colorbar(image, ax=ax, shrink=0.8, label="use (1 = the activity using it most)")
bar.outline.set_visible(False)
title(ax, "Atom use per activity, fold 0 test subjects")
plt.show()

# %% [markdown]
# ### Classifiers on the learned features
#
# `features=sc` hands fold *k*'s features to fold *k*'s classifier. `strategy=` can be left out: it defaults to
# the folds the features were fitted for. Two classifiers share the same five dictionaries; neither run fits a
# dictionary again.

# %%
from sklearn.ensemble import RandomForestClassifier

t0 = time.perf_counter()
sc_lr = hd.fit_evaluate(w, logreg(), features=sc, cache=cache)
sc_rf = hd.fit_evaluate(
    w, RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=0), features=sc, cache=cache
)
print(f"two classifiers x five folds in {time.perf_counter() - t0:.0f} s")
print(sc_lr)
print(sc_rf)

# %% [markdown]
# The guard: these dictionaries were fitted for five folds of six subjects each. Evaluating them leave-one-subject-
# out would test fold 0's dictionary, for example, on subjects it was fitted on, so `fit_evaluate` refuses:

# %%
try:
    hd.fit_evaluate(w, logreg(), features=sc, strategy="loso")
except ValueError as error:
    print("ValueError:", error)

# %% [markdown]
# ## A convolutional autoencoder
#
# `ConvAutoencoderFeatures` (in `har_datasets.features`; it needs the `torch` extra) trains a small network to rebuild
# each standardised window. Three strided convolutions shrink 6 channels × 128 samples to a short sequence, a
# linear layer squeezes that into a **code of 64 numbers**, and a mirror-image decoder rebuilds the window from
# the code. Training uses only the reconstruction error, never the labels, and the code is the feature vector.
# Again, one network per fold, trained on that fold's training subjects:

# %%
from har_datasets.features import ConvAutoencoderFeatures

t0 = time.perf_counter()
ae = hd.fit_features(w, ConvAutoencoderFeatures(), folds, cache=cache)
print(ae, f"fitted in {time.perf_counter() - t0:.0f} s")

fig, ax = plt.subplots(figsize=(6, 3), layout="constrained")
for k, net in ae.extractors.items():
    ax.plot(
        range(1, len(net.loss_curve_) + 1),
        net.loss_curve_,
        color=SERIES[k],
        linewidth=2,
        marker="o",
        markersize=4,
        label=f"fold {k}",
    )
ax.set_xlabel("epoch")
ax.set_ylabel("reconstruction error (MSE)")
ax.legend(frameon=False, fontsize="small", ncols=5, loc="lower left", bbox_to_anchor=(0, 1), borderaxespad=0.2)
style_axes(ax, grid="both")
plt.show()

# %% [markdown]
# How much of a window each representation keeps: one walking window of a fold 0 test subject, rebuilt from
# its sparse code (at most three atoms per 0.5 s patch) and from its 64-number autoencoder code.

# %%
i = test0[np.flatnonzero(w.y[test0] == "walking")[10]]
rebuilt = {
    "sparse coding": d0.reconstruct(w.X[i : i + 1])[0],
    "autoencoder": ae.extractor(0).reconstruct(w.X[i : i + 1])[0],
}
t_win = np.arange(w.X.shape[2]) / w.fs
fig, axes = plt.subplots(3, 1, figsize=(10, 5.5), sharex=True, layout="constrained")
for ax, c in zip(axes, range(3), strict=True):
    ax.plot(t_win, w.X[i, c], color=INK_SECONDARY, linewidth=1, label="measured")
    for (name, R), colour in zip(rebuilt.items(), SERIES, strict=False):
        ax.plot(t_win, R[c], color=colour, linewidth=1.5, label=name)
    ax.set_ylabel(w.channel_names[c].split(".", 1)[1])
    style_axes(ax)
axes[-1].set_xlabel("time in window (s)")
axes[0].legend(frameon=False, fontsize="small", ncols=3, loc="lower right", bbox_to_anchor=(1, 1), borderaxespad=0.2)
title(axes[0], f"Walking, subject {w.subjects[i]} (fold 0 test)")
plt.show()

X0 = w.X[test0]
pd.Series(
    {
        name: float(np.mean((extractor.reconstruct(X0) - X0) ** 2 / X0.var(axis=(0, 2), keepdims=True)))
        for name, extractor in [("sparse coding", d0), ("autoencoder", ae.extractor(0))]
    },
    name="error / variance, fold 0 test windows",
).round(3).to_frame()

# %%
ae_lr = hd.fit_evaluate(w, logreg(), features=ae, cache=cache)
print(ae_lr)

# %% [markdown]
# ## Against hand-crafted features
#
# The baseline is notebook 04's model: the 345 hand-crafted features with the same logistic regression, on the
# same folds. Learned and hand-crafted features can also be combined: `with_columns` appends the same
# precomputed columns to every fold's learned features.

# %%
from har_datasets.features import compute_features

hand = hd.fit_evaluate(w, logreg(), features="hand_crafted", strategy=folds)
both = sc.with_columns(*compute_features(w, "hand_crafted"))
both_lr = hd.fit_evaluate(w, logreg(), features=both, cache=cache)

results = {
    "hand-crafted (345)": hand,
    "sparse coding (128)": sc_lr,
    "sparse coding, random forest": sc_rf,
    "autoencoder (64)": ae_lr,
    "hand-crafted + sparse coding": both_lr,
}
per_fold = pd.DataFrame(
    {name: [f.report.overall.f1.macro for f in r.report.folds] for name, r in results.items()}
).T.rename(columns=lambda k: f"fold {k}")
per_fold.insert(0, "mean", per_fold.mean(axis=1))
per_fold

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4), layout="constrained")
viz.plot_comparison(results, metric="f1_macro", ax=axes[0])
viz.plot_class_delta(hand, both_lr, labels=("hand-crafted", "+ sparse coding"), ax=axes[1])
plt.show()

# %% [markdown]
# **What this shows.** Here the learned features alone fall short of the hand-crafted ones, on every fold:
# 0.873 macro F1 for sparse coding (0.885 with a random forest) and 0.785 for the autoencoder, against 0.942.
# Adding the sparse codes to the hand-crafted features does not help either: 0.939 against 0.942, with no
# activity changing by more than about 0.01. Both representations were learned without labels from about
# 10,000 windows of 24 people, while the hand-crafted set builds in what HAR features are known to need
# (gravity, spectra, peaks). Learned features are more likely to pay off with much more unlabelled data, or with
# sensors and activities the hand-crafted set was not designed for. Either way, fitting per fold keeps a
# comparison like this one fair.

# %% [markdown]
# ## Fitted once, reused
#
# The fitted dictionaries and networks are in the cache, keyed by the windows, the extractor's settings and each
# fold's training subjects. Asking again with the same folds loads them instead of fitting; a different fold,
# or different settings, gives a different key and is fitted afresh.

# %%
t0 = time.perf_counter()
again = hd.fit_features(w, SparseCodingFeatures(fs=w.fs), folds, cache=cache)
print(f"folds loaded from the cache: {list(again.from_cache)} in {time.perf_counter() - t0:.1f} s")
print("same features as before:", np.allclose(again.matrix(3, w), sc.matrix(3, w)))

# %% [markdown]
# ## Deploying
#
# The folds are for **measuring**. To deploy, fit the extractor and the classifier on every subject, as one
# pipeline, and save it with `hd.save_model`. Its performance on new people is what the folds above
# estimated; it cannot be measured on the data it was fitted on.

# %%
deployed = make_pipeline(SparseCodingFeatures(fs=w.fs), StandardScaler(), LogisticRegression(max_iter=2000))
deployed.fit(w.X, w.y)
path = hd.save_model(deployed, Path(tmp.name) / "deployed", meta={"dataset": "uci_har", "flow": "coarse"})
loaded = hd.load_model(path)
print(type(loaded).__name__, [name for name, _ in loaded.steps])
print("predictions:", loaded.predict(w.X[:5]).tolist())

# %% [markdown]
# ## Where to go from here
#
# * **Unlabelled data.** Neither extractor uses labels, so they can learn from far more data than is labelled:
#   the training subjects' unlabelled stretches, or other datasets. Test subjects' data stays out.
# * **Multi-scale.** One extractor per time scale of a ticker (notebook 05), e.g. short atoms for the 1 s
#   windows and an autoencoder for the 20 s context.
# * **Convolutional sparse coding.** Atoms that slide along the whole window rather than fixed patches.

# %%
tmp.cleanup()
