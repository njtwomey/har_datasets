# %% [markdown]
# # 10 · Aligning device orientation
#
# A model learns from the directions of a device's axes: gravity along `x` means upright, along `z` lying down.
# Wear the device another way and every axis points somewhere else, so a model trained on one orientation fails on
# another. That happens **within** a dataset (HHAR's phones sit in a pouch each their own way) and **between**
# datasets (UCI-HAR's phone stands upright on a belt, HHAR's lies flat).
#
# This notebook is a proof of concept of undoing it:
#
# 1. **turning a device properly**: every sensor of a device by the same rotation;
# 2. **random rotations, undone**: turn every recording of a dataset at random, then estimate and undo it;
# 3. **one dataset to another**: train on UCI-HAR, align HHAR to it, predict;
# 4. **within a dataset and across a pool**.
#
# Everything is in `har_datasets.transforms.orientation` (`rotate`, `align` and the `Alignment` it returns) and
# in three flow steps: `Rotate`, `RandomRotation` and `Align`.

# %%
import os
import warnings
from dataclasses import replace
from pathlib import Path

warnings.filterwarnings("ignore")  # keep the tutorial output readable (set before importing the libraries)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import har_datasets as hd
from har_datasets import viz
from har_datasets.flows import (
    AddMagnitude,
    Align,
    Flow,
    Pool,
    RandomRotation,
    Relabel,
    Resample,
    Select,
    VerticalHorizontal,
    Window,
    get_flow,
)
from har_datasets.transforms.orientation import (
    Alignment,
    align,
    cube_rotations,
    distance,
    gyro_agreement,
    rotate,
    rotation_angle,
    signatures,
)
from har_datasets.viz.style import INK, SERIES, legend_above, style_axes, title

# The default data location (./.data_caches) is relative to the working directory: run from the repo root.
while not Path("pyproject.toml").exists() and Path.cwd() != Path.cwd().parent:
    os.chdir("..")

pd.set_option("display.precision", 3)
plt.rcParams["figure.dpi"] = 100

cache = hd.Cache()
logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
METRICS = ["accuracy", "f1_macro", "cohen_kappa", "log_loss", "ece"]

# %% [markdown]
# ## 1 · Turning a device: every sensor together
#
# A device carries several tri-axial sensors: the accelerometer, the gyroscope, often a magnetometer, and signals
# derived from them (`acc_body`, `acc_lp`, jerk). They share one body, so wearing the device differently turns
# every one of them by the same rotation `R`: each measured vector `v` becomes `R v`. `rotate` does exactly that
# for every vector of a placement at once.
#
# How can we tell it was done right? The gyroscope says how fast the device turns, and a direction fixed in the
# world, such as the Earth's magnetic field, must turn the opposite way in the device's frame: `dm/dt = m × ω`.
# `gyro_agreement` measures how much of the change of `m` that explains (1 is perfect). Here is MHEALTH's wrist
# sensor, as recorded and turned in right and wrong ways:

# %%
mh = hd.load("mhealth")
WRIST = "wrist_right"
R = Rotation.from_rotvec([0.4, -1.1, 0.7]).as_matrix()  # any rotation
MIRROR = np.diag([1.0, 1.0, -1.0])  # the z axis flipped: a mirror, not a rotation


def turn(ds, placement, matrices):
    """Each listed modality's x/y/z multiplied by its own matrix, with no checks: for showing mistakes."""
    sessions = []
    for s in ds.sessions:
        data = s.data.astype(np.float64)
        for modality, matrix in matrices.items():
            cols = [ds.channel_names.index(f"{placement}.{modality}.{a}") for a in "xyz"]
            data[:, cols] = data[:, cols] @ np.asarray(matrix).T
        sessions.append(replace(s, data=data.astype(np.float32)))
    return replace(ds, sessions=tuple(sessions))


cases = {
    "as recorded": mh,
    "every sensor turned by R (rotate)": rotate(mh, R, placements=[WRIST]),
    "accelerometer and magnetometer turned, gyroscope not": turn(mh, WRIST, {"acc": R, "mag": R}),
    "mirrored: z flipped on every sensor": turn(mh, WRIST, {"acc": MIRROR, "gyro": MIRROR, "mag": MIRROR}),
    "mirrored, gyroscope also negated": turn(mh, WRIST, {"acc": MIRROR, "gyro": -MIRROR, "mag": MIRROR}),
}
pd.Series({name: gyro_agreement(ds, WRIST, "mag") for name, ds in cases.items()}, name="gyroscope agreement").to_frame()

# %% [markdown]
# Turning every sensor together keeps the agreement exactly; turning some of them breaks it. A mirror breaks it
# too: angular velocity is an axial vector, so under a mirror it changes sign as well, and mirroring all three
# sensors alike is not physical. No way of wearing a device mirrors it, so `rotate` refuses mirrors:

# %%
try:
    rotate(mh, MIRROR)
except ValueError as e:
    print(e)

# %% [markdown]
# The same check run on a dataset as recorded tells whether its sensors share a frame at all: a value near or below
# zero means some axis of the gyroscope or magnetometer is labelled differently from the others.
#
# ## 2 · Random rotations, undone
#
# First a test where the answer is known. UCI-HAR's phone was worn the same way by everyone. `RandomRotation`
# turns every recording (session) by its own random rotation, either by multiples of 90 degrees (axes swapped or
# inverted) or any way at all. `Align` then estimates each session's rotation and turns it back, into the frame the
# sessions share.
#
# How does it estimate a rotation? It compares moments that turn with the device: the direction of the mean
# acceleration (gravity, mostly), the covariance of the accelerometer, of the gyroscope and between the two. For
# every session it tries the 24 rotations that map axes onto axes, then refines the best few over all rotations,
# looking for the one that makes the session's moments most like the shared ones. Every sample is used, labelled or
# not: a held-out subject's rotation must not depend on their labels, which a deployed model would not have. That
# has a cost, as recordings often begin and end with the device in the hand.

# %%
ds = hd.load("uci_har")
coarse = get_flow("coarse")
folds = hd.Folds.make(ds, "kfold-5")
VARIANTS = {
    "as recorded": [],
    "aligned": [Align()],
    "turned by 90° steps": [RandomRotation(rotations="cube")],
    "turned by 90° steps, aligned": [RandomRotation(rotations="cube"), Align(rotations="cube")],
    "turned any way": [RandomRotation()],
    "turned any way, aligned": [RandomRotation(), Align()],
}
results = {}
for name, extra in VARIANTS.items():
    windows = coarse.model_copy(update={"steps": [*coarse.steps, *extra]})(ds, cache=cache)
    results[name] = hd.fit_evaluate(windows, logreg, features="hand_crafted", strategy=folds, cache=cache)
pd.DataFrame({name: r.summary()["mean"] for name, r in results.items()}).loc[METRICS].T

# %%
viz.plot_comparison(results)
plt.show()

# %% [markdown]
# Random rotations cost a lot: the model has to learn every activity in every orientation. Aligning recovers most
# of it (0.714 to 0.899 macro F1, against 0.942 as recorded). Aligning the recordings as they were costs a little
# (0.942 to 0.913): in five of the 61 sessions, the unlabelled stretches move the estimate by about 150 to 160
# degrees from the one the labelled windows alone give. Per subject:

# %%
viz.plot_subjects({k: results[k] for k in ["turned any way, aligned", "turned any way", "as recorded"]})
plt.show()

# %% [markdown]
# How close are the estimates to the truth? The same test on windows, where the random rotations are known: after
# aligning, every session should sit in one shared frame, so the turn that took each session there (the estimate
# times the random rotation) should be the same for all of them.

# %%
w0 = coarse(ds, cache=cache)


def spread(rotations):
    """Angle (degrees) of each rotation from the most central one (the one nearest to all the others)."""
    angles = np.array([[rotation_angle(a @ b.T) for b in rotations] for a in rotations])
    centre = rotations[int(angles.sum(axis=1).argmin())]
    return np.array([rotation_angle(r @ centre.T) for r in rotations])


rows = {}
for kind in ["cube", "any"]:
    random = Alignment.random(w0, "session", kind, seed=0)
    found = align(random.apply(w0), by="session", rotations=kind)
    rows[f"turned ({kind}), then aligned"] = spread([found.rotations[k] @ r for k, r in random.rotations.items()])
own = align(w0, by="session")
rows["as recorded: the rotations align applies"] = np.array([rotation_angle(r) for r in own.rotations.values()])
pd.DataFrame({
    name: {"sessions": len(a), "median (degrees)": np.median(a), "90th percentile": np.percentile(a, 90),
           "within 10 degrees": np.mean(a < 10)}
    for name, a in rows.items()
}).T  # fmt: skip

# %% [markdown]
# Turned by 90-degree steps, 57 of the 61 sessions are put back exactly. Turned any way, the sessions end up
# scattered around the shared frame by about as much as align turns the recordings as they were (a median of about
# 17 degrees): sessions differ in how the phone sat, which would be worth correcting, and in their mix of activities
# and movements, which the moments also see. The two cannot be told apart here.
#
# ## 3 · One dataset to another
#
# Notebook 04a trained on UCI-HAR and tested on HHAR. With the axes as recorded, the model was useless there. Both
# have a phone at the waist recording the accelerometer and gyroscope at 50 Hz, and five activities in common. This
# time the model is trained once, with `hd.fit`: a model fitted on all of a set of windows, to predict others. It
# never sees HHAR's labels; HHAR is aligned to UCI-HAR from its signals alone.

# %%
SHARED = ["sitting", "stairs_down", "stairs_up", "standing", "walking"]
common = [Select(modalities=["acc", "gyro"]), Resample(fs=50)]
window = Window(size=2.56, step=1.28)
recorded = Flow(steps=[*common, Relabel(classes=SHARED)], window=window)
hhar_ds = hd.load("hhar")
uci, hhar = recorded(ds, cache=cache), recorded(hhar_ds, cache=cache)
fitted = hd.fit(uci, logreg, features="hand_crafted")
fitted

# %% [markdown]
# `align(hhar, uci, by="dataset")` finds one rotation for all of HHAR; `by="session"` one per recording:

# %%
one = align(hhar, uci, by="dataset")
per_session = align(hhar, uci, by="session")
one.table()

# %% [markdown]
# About 110 degrees. The mean acceleration (mostly gravity) shows what it does: HHAR's gravity points along the
# phone's `z` axis, UCI-HAR's along `x`, and aligned HHAR's like UCI-HAR's.

# %%
aligned = one.apply(hhar)
pd.DataFrame({name: w.X[:, :3].mean(axis=(0, 2)) for name, w in
              {"UCI-HAR": uci, "HHAR": hhar, "HHAR, aligned": aligned}.items()},
             index=["acc x", "acc y", "acc z"]).T.rename_axis("mean (m/s²)")  # fmt: skip

# %% [markdown]
# Now the scores on HHAR, with the same model each time. For comparison: the orientation-free channels of notebook
# 04a (acceleration along and across gravity, the gyroscope's magnitude), and a model trained on HHAR itself, by
# subject.

# %%
transfer = {
    "as recorded": fitted.evaluate(hhar),
    "aligned to UCI-HAR (one rotation)": fitted.evaluate(aligned),
    "aligned to UCI-HAR (per session)": fitted.evaluate(per_session.apply(hhar)),
}
free = Flow(
    steps=[*common, VerticalHorizontal(keep=False), AddMagnitude(modalities=["gyro"]),
           Select(axes=["vertical", "horizontal", "norm"]), Relabel(classes=SHARED)],
    window=window,
)  # fmt: skip
transfer["orientation-free channels"] = hd.fit_evaluate_transfer(
    free(ds, cache=cache), free(hhar_ds, cache=cache), logreg, features="hand_crafted"
)
folds_hhar = hd.Folds.make(hhar_ds, "kfold-5")
within = hd.fit_evaluate(hhar, logreg, features="hand_crafted", strategy=folds_hhar, cache=cache)
table = pd.DataFrame({name: r.summary()["mean"] for name, r in transfer.items()})
table["trained on HHAR (5 folds)"] = within.summary()["mean"]
table.loc[METRICS].T

# %% [markdown]
# Aligned, the model goes from useless to a macro F1 above that of the orientation-free channels, which throw the
# direction of gravity away instead of correcting it, although its probabilities are less well calibrated (ECE
# 0.268 against 0.238). It is still well short of a model trained on HHAR itself. Per class:

# %%
viz.plot_class_delta(transfer["as recorded"], transfer["aligned to UCI-HAR (one rotation)"],
                     labels=("as recorded", "aligned"))  # fmt: skip
plt.show()

# %% [markdown]
# Is the estimate a good rotation? A check that uses HHAR's labels, which the alignment never saw: score each of the
# 24 rotations that map axes onto axes (on a quarter of HHAR's windows), and set each score against how unlike
# UCI-HAR's moments HHAR's are after that rotation (`distance`).

# %%
quarter = hhar[np.arange(0, len(hhar), 4)]
reference = next(iter(signatures(uci, "dataset").values()))
target = next(iter(signatures(hhar, "dataset").values()))
sweep = pd.DataFrame([
    {"distance": distance(reference, target, r), "f1_macro": fitted.evaluate(rotate(quarter, r)).pooled()["f1_macro"]}
    for r in cube_rotations()
])  # fmt: skip
estimate = one.rotations[("hhar", "waist")]
best = {"distance": distance(reference, target, estimate),
        "f1_macro": fitted.evaluate(rotate(quarter, estimate)).pooled()["f1_macro"]}  # fmt: skip

fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
ax.scatter(sweep["distance"], sweep["f1_macro"], s=40, color=SERIES[0], zorder=3, label="a 90° rotation")
ax.scatter(sweep.loc[0, "distance"], sweep.loc[0, "f1_macro"], s=90, facecolors="none", edgecolors=INK,
           linewidths=1.5, zorder=4, label="as recorded")  # fmt: skip
ax.scatter(best["distance"], best["f1_macro"], s=160, marker="*", color=SERIES[1], zorder=5, label="the estimate")
ax.set_xlabel("distance between the moments after rotating (lower: more alike)")
ax.set_ylabel("macro F1 on HHAR")
pad = legend_above(ax)
style_axes(ax, grid="both")
title(ax, "Every 90° rotation of HHAR, and the estimated one", pad=pad)
plt.show()
print(f"best 90° rotation: {sweep['f1_macro'].max():.3f}   estimate: {best['f1_macro']:.3f}")

# %% [markdown]
# The moments do not rank the 90-degree rotations perfectly: the one most like UCI-HAR is not the one that scores
# best. The phone's true rotation is between them, and the refined estimate, about 110 degrees about a tilted axis,
# scores better than any of them.
#
# The fitted model predicts new windows with no labels at all: `fitted.predict` gives every window's predicted
# activity and class probabilities, as a deployed model would.

# %%
fitted.predict(aligned).drop(columns=["index", "y_true"]).head()

# %% [markdown]
# ## 4 · Within a dataset, and across a pool
#
# HHAR's recordings are not consistent among themselves either. The rotation that takes each session to UCI-HAR's
# frame differs between phone models (about 127 degrees on average for the Nexus 4s, 145 for the S3s) and varies by
# 25 to 30 degrees (standard deviation) within each model, except the rarely used second S3 mini:

# %%
devices = {f"{s.subject}/{i}": s.meta["device"] for i, s in enumerate(hhar_ds.sessions)}
angles = per_session.table().assign(device=lambda t: t["session"].map(devices))
angles.groupby("device")["angle"].describe()[["count", "mean", "std", "25%", "75%"]]

# %% [markdown]
# `Align()` in the flow puts every HHAR session into the frame they share. HHAR's own score, by subject, hardly
# changes, but its log loss falls a lot (0.707 to 0.447):

# %%
hhar_aligned = Flow(steps=[*common, Align(), Relabel(classes=SHARED)], window=window)(hhar_ds, cache=cache)
within_aligned = hd.fit_evaluate(hhar_aligned, logreg, features="hand_crafted", strategy=folds_hhar)
pd.DataFrame({"as recorded": within.summary()["mean"], "aligned": within_aligned.summary()["mean"]}).loc[METRICS].T

# %% [markdown]
# A **pool** (notebook 09) stacks several datasets into one set of windows, with subjects named
# `<dataset>:<subject>`. `align(pool, by="dataset")` estimates one rotation per dataset into the frame they share,
# and `by="session"` one per recording of every dataset. Leaving one dataset out at a time (`strategy="lodo"`)
# shows what each buys, here for the two waist datasets and their common activities:

# %%
pool = Pool(sites=["waist"], modalities=["acc", "gyro"], fs=50, classes="common", window=window)
P = pool(cache=cache).labelled()
lodo = {"as recorded": hd.fit_evaluate(P, logreg, features="hand_crafted", strategy="lodo", cache=cache)}
for by in ["dataset", "session"]:
    lodo[f"aligned by {by}"] = hd.fit_evaluate(align(P, by=by).apply(P), logreg, features="hand_crafted",
                                               strategy="lodo")  # fmt: skip
pd.DataFrame({
    name: {**{f"test on {f.test_dataset or f.test_subjects[0].split(':')[0]}": f.report.overall.f1.macro
              for f in r.report.folds}, "mean": r.summary().loc["f1_macro", "mean"]}
    for name, r in lodo.items()
}).T.rename_axis("macro F1")  # fmt: skip

# %% [markdown]
# As recorded, neither dataset's model works on the other. One rotation per dataset brings the pool to a mean macro
# F1 of 0.54, and one per session to 0.59, about what aligning HHAR to UCI-HAR directly gave above.

# %% [markdown]
# ## Summary
#
# * A device's sensors turn together: `rotate` (and the `Rotate` step) turns every vector of a placement by one
#   rotation, and refuses mirrors. `gyro_agreement` checks that a dataset's sensors share a frame.
# * `align(target, reference, by=...)` estimates rotations per `"session"`, `"subject"` or `"dataset"`, to another
#   dataset or to the frame the target's groups share, from moments of the accelerometer and gyroscope. It returns
#   an `Alignment` (`.apply`, `.table`, `.inverse`), for datasets or windows, pools included.
# * `RandomRotation` and `Align` put the same in a flow: a test of how much a method depends on orientation, and its
#   remedy.
# * Random rotations of UCI-HAR are largely undone (macro F1 0.71 turned, 0.90 aligned, 0.94 as recorded). From
#   UCI-HAR to HHAR, aligning turns a useless model (0.08) into one that beats orientation-free channels (0.63
#   against 0.61). Across a pool it helps too; within HHAR it improves the log loss but not the score.
# * This is a proof of concept: the estimate relies on moments that also depend on the mix of activities, on the
#   person and on unlabelled stretches, so it is most reliable for long recordings with the same activities.
#
# **Next:** [11_custom_modalities](11_custom_modalities.ipynb) adds sensors of new kinds, with the SPHERE challenge
# data.
