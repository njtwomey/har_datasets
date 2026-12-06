# %% [markdown]
# # 07 · Sequence models: using the order of windows
#
# Every model so far labels each window on its own. But windows of one recording are not independent: activities
# last for many windows, and some tend to follow others. A window-by-window classifier ignores that, so its
# predictions **flicker**: a few windows of "standing" inside a long walk, or "sitting" and "lying" alternating.
#
# A **sequence model** labels a whole stretch of windows jointly. This notebook follows Hoefel and Elkan's
# two-stage approach ("Learning a two-stage SVM/CRF sequence classifier", CIKM 2008):
#
# 1. **Stage 1**: any classifier gives each window's class probabilities (here: logistic regression on
#    hand-crafted features).
# 2. **Stage 2**: a **linear-chain conditional random field (CRF)** takes those probabilities as its evidence. It
#    learns how far to trust them (a temperature) and how activities follow each other (a score for every
#    transition), then finds the most likely sequence of activities.
#
# The detail that matters is **what stage 2 is trained on**. Stage 1's outputs on its own training windows are
# overconfident, because it has seen them. A CRF trained on those would learn to trust stage 1 far too much. So
# stage 2 is trained on stage-1 probabilities for windows stage 1 was **not** fitted on: within each outer
# training fold, an inner split by subject gives held-out probabilities for every training window. Stage 1 is
# then refitted on the whole training fold.
#
# Two baselines frame it: stage 1 alone, and an **HMM smoother**. The HMM treats the same probabilities, divided
# by the class priors, as likelihoods, and counts transition probabilities from the training labels: plain
# temporal smoothing, with nothing learned.

# %%
import warnings

warnings.filterwarnings("ignore")  # keep the tutorial output readable (set before importing the libraries)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import har_datasets as hd
from har_datasets import viz
from har_datasets.flows import Flow, Resample, Select, Window
from har_datasets.models import LinearChainCRF, TwoStageClassifier
from har_datasets.viz.style import title

pd.set_option("display.precision", 3)
plt.rcParams["figure.dpi"] = 100
cache = hd.Cache(models=True)  # also keeps every fold's fitted model, to look inside them later

# %% [markdown]
# ## Two kinds of recording
#
# * `uci_har`: a scripted protocol. 30 subjects with a smartphone on the waist stand, sit and lie in a fixed
#   order, then walk and climb stairs. Its labels include the six **postural transitions** between standing,
#   sitting and lying: `stand_to_sit`, `sit_to_stand`, `sit_to_lie`, `lie_to_sit`, `stand_to_lie` and
#   `lie_to_stand`. Each lasts two and a half to five seconds on average, so it covers only two to four windows.
#   The transitions are labelled directly between the postures, with no unlabelled gap, so a recording reads
#   standing, stand_to_sit, sitting, sit_to_stand, standing, and so on. That order is what a sequence model can
#   learn.
# * `harth`: free living. 22 subjects wore two accelerometers (lower back and thigh) for one to two hours of
#   their normal day, labelled from video. Activities are short, often interrupted, and very unequal in time:
#   most of the day is sitting, standing and walking.
#
# Both use the benchmark's accelerometer-only flow (50 Hz, 2.56 s windows, 50 % overlap), so windows and features
# come from the cache. Each window takes its most common label, which keeps the transitions as classes of their
# own: `uci_har` has twelve classes, the six transitions among them. Folds are fixed per dataset, so every model
# is tested on the same subjects.

# %%
flow = Flow(steps=[Select(modalities=["acc", "acc_body"]), Resample(fs=50)], window=Window(size=2.56, step=1.28))
data = {name: flow(hd.load(name), cache=cache) for name in ["uci_har", "harth"]}
folds = {name: hd.Folds.make(w, "kfold-5") for name, w in data.items()}
for name, w in data.items():
    print(f"{name}: {w}, {len(np.unique(w.sequences[:, 0]))} recordings")

# %% [markdown]
# ## Stage 1, then three sequence models
#
# All four use the same stage-1 classifier, features and folds:
#
# * **stage 1**: logistic regression alone;
# * **HMM**: the HMM smoother on its probabilities;
# * **CRF (temperature)**: `TwoStageClassifier(base)`, which learns one temperature for the log-probabilities,
#   a bias per class and the transition scores;
# * **CRF (linear)**: `unary="linear"`, which learns a full matrix from stage-1 log-probabilities to class scores,
#   so it can also learn which confusions to expect.
#
# `fit_evaluate` passes `sequences=` (each window's recording and start time, `windows.sequences`) to any
# model whose `fit` accepts it, so nothing else changes.

# %%
base = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
MODELS = {
    "stage 1": base,
    "HMM": TwoStageClassifier(base, second="hmm"),
    "CRF (temperature)": TwoStageClassifier(base),
    "CRF (linear)": TwoStageClassifier(base, unary="linear"),
}
results = {
    name: {
        m: hd.fit_evaluate(w, model, features="hand_crafted", strategy=folds[name], cache=cache)
        for m, model in MODELS.items()
    }
    for name, w in data.items()
}

# %%
WINDOW = ["f1_macro", "accuracy"]
SEGMENT = ["segment_f1_50", "segment_edit", "over_segmentation", "switches_per_minute"]
table = pd.concat(
    {name: pd.DataFrame({m: r.summary()["mean"][WINDOW + SEGMENT] for m, r in by_model.items()}).T
     for name, by_model in results.items()}
)  # fmt: skip
table

# %% [markdown]
# The window metrics (`f1_macro`, `accuracy`) score every window alone. The **segment metrics** score the
# predictions as a sequence (`evaluation.timeline`, in every report):
#
# * `segment_f1_50`: segmental F1 at an intersection over union of 0.5. A predicted segment (a run of one
#   label) counts as a hit if it overlaps a true segment of the same activity by at least half their union.
# * `segment_edit`: 1 minus the edit distance between the true and predicted sequences of activities, relative
#   to the longer one. It is 1 when the predictions go through the same activities in the same order.
# * `over_segmentation`: predicted segments per true segment. Flicker pushes it above 1; over-smoothing, which
#   merges or drops short activities, pushes it below 1.
# * `switches_per_minute`: predicted changes of activity per minute of recording.
#
# Stage 1 alone flickers: on both datasets it predicts well over one segment per true segment (1.8 on `uci_har`,
# 1.6 on `harth`).
#
# On `uci_har`, all three sequence models remove the flicker. Over-segmentation drops from 1.8 to about 1, and
# segmental F1 rises from 0.58 to 0.87 (linear CRF), 0.88 (HMM) and 0.92 (temperature CRF). The window scores rise
# too: macro F1 goes from 0.74 to 0.83 with the linear CRF, 0.84 with the HMM and 0.87 with the temperature CRF,
# which also has the best accuracy, segmental F1 and edit score. Per class, on all out-of-fold predictions together:

# %%
def per_class(name: str) -> pd.DataFrame:
    """F1 per class of every model, on all out-of-fold predictions together, commonest class first."""
    f1 = pd.DataFrame({m: r.report.pooled.per_class_frame()["f1"] for m, r in results[name].items()})
    support = results[name]["stage 1"].report.pooled.per_class_frame()["support"]
    f1.insert(0, "share of windows", support / support.sum())
    return f1.astype(float).sort_values("share of windows", ascending=False)


def plot_deltas(name: str) -> None:
    """Change in F1 per class from stage 1 to the HMM (left) and to the temperature CRF (right)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), layout="constrained")
    for ax, model in zip(axes, ["HMM", "CRF (temperature)"], strict=True):
        viz.plot_class_delta(results[name]["stage 1"], results[name][model], labels=("stage 1", model), ax=ax)
    fig.suptitle(name, x=0.01, ha="left", fontweight="bold")
    plt.show()


per_class("uci_har")

# %%
plot_deltas("uci_har")

# %% [markdown]
# The gain is in the transitions. Stage 1 gets F1 between 0.53 and 0.69 on them: a transition covers
# only two to four windows, and those windows also hold some of the posture before or after it. Every sequence
# model raises all six: the HMM to between 0.72 and 0.78, the linear CRF to between 0.68 and 0.79, and the
# temperature CRF to between 0.75 and 0.91. In the plots, the six longest bars of both panels are the six
# transitions, and no class gets worse; the postures and the moving activities gain 0.05 at most. With the
# temperature CRF, the transitions out of lying gain the most: `lie_to_stand` rises from 0.53 to 0.91 and
# `lie_to_sit` from 0.57 to 0.88. `sit_to_stand`, the shortest transition (2.6 s on average), gains the least.
#
# Short classes are usually the ones smoothing removes, as on `harth` below. These gain because they are not
# random interruptions: a transition always comes between two particular postures, and the sequence models learn
# that (see the transition scores further down).
#
# On `harth`, the simplest smoother wins. The HMM improves macro F1 (0.73 to 0.78), segmental F1 and the edit
# score. The temperature CRF smooths far too much: with an over-segmentation of 0.33, it predicts one segment for
# every three true ones, merging short activities into their neighbours, and its macro F1 (0.71) falls below stage
# 1's. The linear CRF lies in between on the segment metrics, with the temperature CRF's macro F1. The short
# activities here are a different kind from the transitions of `uci_har`: shuffling, or resting on a bike,
# interrupts other activities at no fixed point. Per class:

# %%
per_class("harth")

# %%
plot_deltas("harth")

# %% [markdown]
# The HMM makes no class more than 0.01 worse and gains most on rare ones: `cycling_inactive` (+0.11), the stairs
# (+0.08), `cycling_standing` and `cycling_standing_inactive` (+0.06). The temperature CRF gains on the stairs and
# `cycling_standing` too, but loses 0.34 on `shuffling`, 0.15 on `cycling_standing_inactive` and 0.05 on
# `cycling_inactive`: the short, rare bouts it merges into their neighbours.
#
# ## What it looks like
#
# The first two and a half minutes of one `uci_har` recording (subject 4), the part of the protocol with the
# postures and all six transitions, then ten minutes of a `harth` recording: the true activities, then each
# model's.

# %%
fig, axes = plt.subplots(2, 1, figsize=(12, 8), layout="constrained")
viz.plot_timeline(results["uci_har"], subject="4", session=6, start=0, end=150, ax=axes[0])
viz.plot_timeline(results["harth"], ax=axes[1], start=1200, end=1800)
plt.show()

# %% [markdown]
# On `uci_har`, stage 1 flickers between standing and sitting, and around each transition it mixes the transition
# classes up (`stand_to_lie` inside `stand_to_sit`, `lie_to_stand` inside `lie_to_sit`). All three sequence
# models go through the twelve true segments in the right order, with each transition at most a couple of windows
# early or late. For the temperature CRF this recording is typical: over all recordings, it gets a median of 96 %
# of the windows in this part of the protocol right (95 % here). It can fail too. For subject 21, stage 1 takes much
# of a stretch of sitting for standing, and every sequence model then labels the whole stretch standing. Smoothing
# makes such an error consistent; it cannot fix it.
#
# On `harth`, stage 1 flickers between walking, standing and the stairs. The HMM keeps a few of the short bouts of
# shuffling; the temperature CRF keeps a single window of it and merges short stretches into their neighbours.
#
# ## What the CRF learned
#
# The transition scores are the CRF's view of how activities follow each other. High scores on the diagonal mean
# activities persist from one window to the next; off the diagonal, the higher the score, the likelier the change.
# The temperature says how much the CRF trusts stage 1. Above 1, the held-out probabilities were overconfident and
# are softened.

# %%
# uci_har in its own label order: moving, the three postures, then the six transitions between them
ORDER = {"uci_har": [c for c in hd.load("uci_har").info.labels.values() if c]}
fig, axes = plt.subplots(1, 2, figsize=(15, 6), layout="constrained")
for ax, (name, by_model) in zip(axes, results.items(), strict=True):
    fitted = by_model["CRF (temperature)"].model(0, cache)  # fold 0's fitted model, from the cache
    A = fitted.transitions_
    order = ORDER.get(name, list(A.index))
    A = A.loc[order, order]
    limit = np.abs(A.to_numpy()).max()
    image = ax.imshow(A.to_numpy(), cmap="RdBu_r", vmin=-limit, vmax=limit)
    ax.set_xticks(range(len(A)), A.columns, rotation=60, ha="right")
    ax.set_yticks(range(len(A)), A.index)
    ax.set_xlabel("next activity")
    ax.set_ylabel("previous activity")
    fig.colorbar(image, ax=ax, shrink=0.7, label="transition score")
    title(ax, f"{name}: transition scores (fold 0), temperature {fitted.temperature_:.2f}")
plt.show()

# %% [markdown]
# On `uci_har`, the scores trace the protocol. Off the diagonal, eleven scores are positive, and they are exactly
# the moves into and out of a transition: `standing` to `stand_to_sit` (2.5) and `stand_to_sit` to `sitting`
# (2.8), `sitting` to `sit_to_lie` (2.7) and `sit_to_lie` to `lying` (1.3), and so on. A direct change from one
# posture to another, which never happens without a transition in between, scores below zero: `sitting` to
# `standing` is the lowest score of all, at -2.2. The row of `lie_to_stand` has no positive score off the diagonal.
# It always ends the posture part of the protocol and is followed by an unlabelled pause before the walking, so the
# CRF never saw what comes after it. The moving activities are separated by such pauses too, so their rows only say
# that they persist.
#
# On both datasets the CRF discounts stage 1 heavily, with temperatures well above 1 (5.77 on `uci_har` and 3.66
# on `harth` in fold 0; 4.3 to 5.9 over the five folds of `uci_har`). A likely reason is that consecutive windows
# overlap by half, so their evidence is not independent. On `uci_har` that costs little: the order of activities
# is fixed, and the transition scores alone say that standing which turns into sitting must pass through
# `stand_to_sit`. On `harth` it explains the over-smoothing. The CRF is fitted to make the training sequences as
# likely as possible, and long stretches of sitting, walking and standing dominate that likelihood. Smoothing is
# right there. It is wrong for the short bouts of shuffling, or of resting on a bike, but those cost little
# likelihood. The HMM trusts stage 1 as it is and divides by the class priors, which favours rare activities. The
# linear CRF can learn per class how far to trust stage 1, so it over-smooths less.
#
# A learned second stage is not automatically better than counting. Always compare it with the HMM smoother.
#
# ## Are the gains real?
#
# `hd.compare` (notebook 08) tests the differences per subject. Because the folds are fixed, every model was
# tested on the same subjects. Two questions: does each sequence model improve macro F1, and does it improve the
# segments?

# %%
for name, by_model in results.items():
    for metric in ["f1_macro", "segment_f1_50"]:
        c = hd.compare(by_model, metric, reference="stage 1")
        print(f"{name}, {metric}:")
        print(c.table()[["a", "b", "mean_difference", "ci_low", "ci_high", "wins", "losses", "p_adjusted"]]
              .round(3).to_string(index=False), "\n")  # fmt: skip

# %%
fig = plt.figure(figsize=(15, 4.6), layout="constrained")
for panel, (name, by_model) in zip(fig.subfigures(1, 2), results.items(), strict=True):
    panel.suptitle(name, x=0.02, ha="left", fontweight="bold")
    viz.plot_differences(hd.compare(by_model, "segment_f1_50", reference="stage 1"), ax=panel.subplots())
plt.show()

# %% [markdown]
# Each difference is stage 1 minus the sequence model, so a point left of zero means the model beat stage 1 (the
# colours read from stage 1's side: "significantly worse" means stage 1 is worse).
#
# On `uci_har`, every sequence model improves segmental F1 for all 30 subjects, and macro F1 for 29 (HMM), 28
# (temperature CRF) or 27 (linear CRF) of them. All of these differences are significant after correction. On
# `harth`, the HMM's gain in macro F1 is significant too: it is better for 19 of the 22 subjects (adjusted
# p = 0.001). Neither CRF's macro F1 differs significantly from stage 1's: per subject, the temperature CRF is worse
# for 14 of the 22 and better for 8, and on average the two are within 0.01. No difference in segmental F1 survives
# the correction.

# %% [markdown]
# ## A CRF on the features directly
#
# `LinearChainCRF` is the one-stage alternative: a CRF whose class scores are a linear function of the features
# themselves, trained jointly with the transitions. It is a linear model, like logistic regression, so on
# `uci_har` it can be set beside stage 1:

# %%
direct = hd.fit_evaluate(
    data["uci_har"], LinearChainCRF(), features="hand_crafted", strategy=folds["uci_har"], cache=cache
)
pd.DataFrame({
    "stage 1": results["uci_har"]["stage 1"].summary()["mean"],
    "linear-chain CRF": direct.summary()["mean"],
}).loc[WINDOW + SEGMENT].T  # fmt: skip

# %% [markdown]
# Trained jointly on the features, it beats stage 1 by a wide margin (macro F1 0.833 against 0.740, segmental F1
# 0.88 against 0.58) and almost exactly matches the HMM (0.835 and 0.88). It stays below the two-stage temperature
# CRF (0.870 and 0.92).
#
# ## Summary
#
# * `TwoStageClassifier(base)` adds a learned sequence model to any probabilistic classifier. Stage 2 is trained
#   on held-out stage-1 probabilities, by subject, inside each training fold.
# * Segment metrics are in every report and show what per-window scores miss: flicker, merged activities, missed
#   short ones.
# * Short activities at fixed points of a sequence, like the postural transitions of `uci_har`, are where sequence
#   models help most. Every smoother raises their F1, the temperature CRF most (from between 0.53 and 0.69 with
#   stage 1 to between 0.75 and 0.91), and its transition scores recover the protocol: posture, transition, posture.
# * Short activities that interrupt others at random, like shuffling in `harth`, are where a learned CRF can
#   hurt: on the free-living `harth` the temperature CRF over-smooths and the HMM wins. Compare against the HMM
#   smoother. A learned CRF earns its place only where it beats plain smoothing, as the temperature CRF does on
#   `uci_har` (higher window scores, segmental F1 and edit score).
# * Next: notebook 08 tests such differences statistically, on one dataset and across many.
