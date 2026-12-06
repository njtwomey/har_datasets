# %% [markdown]
# # 11 · Custom modalities: the SPHERE challenge
#
# Every dataset so far had its sensors on the body: accelerometers, gyroscopes, magnetometers, a heart-rate strap.
# Their modalities (`acc`, `gyro`, ...) and placements (`wrist_right`, `chest`, ...) come from one vocabulary, so
# that datasets can be compared and combined. The SPHERE challenge (Twomey et al., 2016) adds sensors that are not
# worn: four wireless access points that report the signal strength (RSSI) of a wrist-worn accelerometer's radio
# packets, cameras in three rooms (published only as the bounding box of the person in view) and a motion sensor
# (PIR, passive infrared) in every room.
#
# None of them is in the built-in vocabulary, and adding them did not change it. The dataset's module **registers**
# the modalities and sites it uses, and from then on they behave like the built-in ones. This notebook:
#
# 1. shows what SPHERE registers, and how its irregular streams end up on one 20 Hz grid;
# 2. plots a recording with every kind of sensor;
# 3. registers a modality of its own, adds it with a custom transform (`Apply`) and writes a feature extractor that
#    reads each channel's kind;
# 4. compares the sensors at recognising the 20 activities, with the same simple features and model, subject-wise;
# 5. does the same for a second task: which room the participant is in.

# %%
import os
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")  # keep the tutorial output readable (set before importing the libraries)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

import har_datasets as hd
from har_datasets import viz
from har_datasets.core import vocabulary as voc
from har_datasets.core.info import ChannelSpec
from har_datasets.datasets.catalogue import sphere_challenge
from har_datasets.features import WindowFeatures
from har_datasets.flows import Apply, Flow, Select, Task, Window
from har_datasets.viz.style import title

# The default data location (./.data_caches) is relative to the working directory: run from the repo root.
while not Path("pyproject.toml").exists() and Path.cwd() != Path.cwd().parent:
    os.chdir("..")

pd.set_option("display.precision", 3)
pd.set_option("display.max_colwidth", 100)
plt.rcParams["figure.dpi"] = 100

ds = hd.load("sphere_challenge")
ds

# %% [markdown]
# ## 1 · What SPHERE registers
#
# Loading the dataset imported its module, `har_datasets.datasets.catalogue.sphere_challenge`, which declares its
# sensors when it is imported:
#
# ```python
# register_modality("rssi", "dBm", description="received signal strength of a wearable's radio packets at ...")
# register_modality("pir", "1", kind="binary", description="passive infrared motion sensor: 1 while it detects ...")
# register_site("kitchen", description="room: kitchen")
# register_site("kitchen_ap", description="wireless access point: kitchen")
# ```
#
# A modality has a unit, a description and a **kind**, which transforms can consult: `vector` (the x, y and z axes
# of a sensor's own frame), `scalar` (one value per channel) or `binary` (0/1 states). The vocabulary now holds the
# nine built-in modalities and five from SPHERE:

# %%
pd.DataFrame([vars(m) for m in voc.known_modalities().values()]).set_index("name")

# %% [markdown]
# The built-in table, `voc.MODALITIES`, still has only its nine entries: registering adds to the vocabulary without
# editing it, and PIR, RSSI and video stay out of the core. Sites work the same way. The built-in ones are places
# on the body and take a side (`wrist_left`); SPHERE's are places in the house, used without one:

# %%
print("built-in modalities:", ", ".join(voc.MODALITIES))
pd.DataFrame([vars(s) for s in voc.known_sites().values() if not s.builtin]).set_index("name")

# %% [markdown]
# ## 2 · Channels on one clock
#
# Every channel is still `<placement>.<modality>.<axis>`: `kitchen.pir.value` is the kitchen's motion sensor,
# `kitchen_ap.rssi.value` the signal strength at the kitchen's access point, `living.video_3d.centre_z` how far the
# person is from the living-room camera. Per modality:

# %%
channels = pd.DataFrame([{"modality": c.modality, "placement": c.placement, "axis": c.axis, "unit": c.unit,
                          "kind": c.kind} for c in ds.channels])  # fmt: skip
channels.groupby("modality", sort=False).agg(
    channels=("axis", "size"),
    placements=("placement", lambda p: ", ".join(dict.fromkeys(p))),
    axes=("axis", lambda a: ", ".join(dict.fromkeys(a))),
    unit=("unit", "first"),
    kind=("kind", "first"),
)

# %% [markdown]
# The streams come on different, irregular clocks: accelerometer packets about every 50 ms with gaps, an RSSI
# value only when an access point receives a packet, video frames about every 31 ms but only while somebody is in
# view, PIR as on/off intervals. The builder puts all of them on one 20 Hz grid, with one rule per stream (the full
# rules are in `ds.info.notes`):
#
# | stream | on the grid |
# | --- | --- |
# | accelerometer | interpolated between packets at most 1 s apart; a longer gap splits the recording into sessions |
# | RSSI | interpolated between packets at most 1 s apart; -110 dBm, the documented floor, when nothing arrived |
# | video | interpolated between detections at most 1 s apart; nobody in view: `video_in_view` 0, coordinates 0 |
# | PIR | 1 inside an activation interval, 0 outside |
#
# Missing data is never NaN: a dataset's values must be finite, so absence is a value (the RSSI floor) or a channel
# of its own (`video_in_view`). How often each stream has something to say:

# %%
X = np.concatenate([s.data for s in ds.sessions])
present = {}
for i, c in enumerate(ds.channels):
    if c.modality == "rssi":
        present[c.name] = (X[:, i] > sphere_challenge.RSSI_FLOOR).mean()
    elif c.kind == "binary":
        present[c.name] = X[:, i].mean()
pd.Series(present).to_frame("share of the time")

# %% [markdown]
# Each access point hears the wearable between 22% and 52% of the time. The lounge access point reported only in
# recordings 1 to 5 and the study one only in 7 to 10 (recording 6 has neither), so both sit at the floor for
# about half of the recordings. A
# motion sensor is on between 1% (bedroom 1) and 9% (living room) of the time. Somebody is in view of the hallway
# camera 2% of the time, and of the kitchen and living-room cameras about a fifth of the time each.
#
# The labels follow the same idea. One or two annotators labelled every recording; a sample takes the label that
# more than half of them gave it, so with two annotators only what they agree on is labelled. The room the
# participant is in is a second task, `location`, labelled by the same rule:

# %%
print(f"{len(ds.subjects)} recordings, {len(ds.sessions)} sessions, {ds.duration_hours:.2f} h;",
      f"labelled: activity {1 - ds.class_durations().iloc[0] / ds.n_samples * ds.fs:.0%},",
      f"location {1 - ds.task('location').class_durations().iloc[0] / ds.n_samples * ds.fs:.0%}")  # fmt: skip
fig, axes = plt.subplots(1, 2, figsize=(13, 6), layout="constrained", width_ratios=[1.4, 1])
viz.plot_class_durations(ds, ax=axes[0])
viz.plot_class_durations(ds.task("location"), ax=axes[1])
title(axes[1], "sphere_challenge: time per room")
plt.show()

# %% [markdown]
# The 4.32 hours are cut into 139 sessions because the accelerometer has gaps (a gap over 1 s starts a new
# session); recordings 8 and 9 alone have 84 of them. Standing is two fifths of the labelled time (91.5 minutes)
# and jumping 0.6 minutes, so the classes are very unequal. The rooms are more even, from 0.9 minutes in the study
# to 89.3 in the living room.
#
# ## 3 · A recording
#
# `viz.plot_session` draws any channels, built-in or not. Five minutes of the first recording, one subplot per
# modality (the cameras' distance only, `video_3d.centre_z`, of the 3D features):

# %%
shown = [c.name for c in ds.channels
         if c.modality in {"acc", "rssi", "pir", "video_in_view"} or c.axis == "centre_z"]  # fmt: skip
viz.plot_session(ds, 0, channels=shown, subplots="modality", start=300, duration=300)
plt.show()

# %% [markdown]
# Until 426 s the participant is in the living room, lying down, sitting and standing: the lounge access point
# hears the wearable best, the living room's motion sensor fires now and then, and its camera sees them 2.1 to
# 3.2 m away, with gaps of a second or two. Then about seven seconds in the hall, walking away from the hall camera
# (up to 7.3 m), while the upstairs access point picks up a few packets. From 434 s they are in the kitchen: its
# access point takes over and its motion sensor and camera follow. A motion sensor fires only on movement, so a
# person standing still leaves it off, and the 0/1 channel `video_in_view` shows every time a camera loses them.
#
# ## 4 · Your own modality, transform and features
#
# Nothing above needed SPHERE-specific code outside its module, and the same goes for your own additions. Three
# small ones:
#
# * a **modality**, registered here: the aspect ratio of a person's 2D bounding box. Someone standing is taller than
#   wide, someone lying wider than tall;
# * a **transform** that computes it from the box corners, used in a flow through `Apply`, which calls any importable
#   `function(ds, **params)` (here a function of this notebook, `__main__:box_aspect`);
# * a **feature extractor** that reads each channel's kind.

# %%
voc.register_modality("video_aspect", "1", description="height / width of a person's 2D bounding box")


def box_aspect(ds):
    """Add every camera's bounding-box aspect ratio (height / width), 0 while nobody is in view."""
    rooms = list(dict.fromkeys(c.placement for c in ds.channels if c.modality == "video_2d"))
    column = {name: i for i, name in enumerate(ds.channel_names)}
    added = [ChannelSpec(placement=room, modality="video_aspect", axis="value", unit="1") for room in rooms]

    def add(data):
        ratios = []
        for room in rooms:
            width = data[:, column[f"{room}.video_2d.br_x"]] - data[:, column[f"{room}.video_2d.tl_x"]]
            height = data[:, column[f"{room}.video_2d.br_y"]] - data[:, column[f"{room}.video_2d.tl_y"]]
            ratios.append(np.where(width > 0, height / np.maximum(width, 1.0), 0.0))
        return np.column_stack([data, *ratios])

    return ds.map_sessions(add, channels=(*ds.channels, *added))


VIDEO = ["video_in_view", "video_2d", "video_3d"]
aspect = Apply(function="__main__:box_aspect")
Flow(steps=[Select(modalities=VIDEO), aspect]).trace(ds)[["step", "channels", "added"]]

# %% [markdown]
# The flow records the step as data (the function's import path, its parameters and a `version`), not the code, so
# bump `version` when the function changes if you cache results. Does the new channel mean anything? Its median
# while a person is in view of the living-room camera, for the activities seen there most:

# %%
video = aspect(Select(modalities=VIDEO)(ds)).to_frame()
in_view = video[video["living.video_in_view.value"] == 1]
in_view.groupby("activity", observed=True)["living.video_aspect.value"].agg(["median", "size"]).sort_values(
    "size", ascending=False).head(6).rename(columns={"size": "samples"})  # fmt: skip

# %% [markdown]
# Standing and walking boxes are more than twice as tall as wide (medians 2.4 and 2.2), sitting ones 1.4 times,
# and lying ones are wider than tall (0.75): one number that tells the postures apart, from a camera that knows
# nothing about activities.
#
# The feature extractor subclasses `WindowFeatures`, the base class of the built-in extractors, so it works wherever
# they do. It looks up each channel's modality in the vocabulary and picks very basic features by kind: for a
# binary channel, the share of the window it is on and how often it switches; for any other, the mean, standard
# deviation, minimum and maximum. Three windows with someone moving in the kitchen:

# %%
class KindFeatures(WindowFeatures):
    """Very basic features chosen by each channel's kind."""

    def __init__(self, channel_names=None):
        self.channel_names = channel_names

    def _kinds(self):
        return [voc.get_modality(name.split(".")[1]).kind for name in self.channel_labels()]

    def _compute(self, X):  # X: (windows, channels, time)
        columns = []
        for x, kind in zip(X.transpose(1, 0, 2), self._kinds(), strict=True):
            if kind == "binary":
                columns += [x.mean(axis=1), (np.diff(x, axis=1) != 0).sum(axis=1)]
            else:
                columns += [x.mean(axis=1), x.std(axis=1), x.min(axis=1), x.max(axis=1)]
        return np.column_stack(columns)

    def _feature_names(self):
        stats = {"binary": ["on", "switches"]}
        return [f"{name}__{s}" for name, kind in zip(self.channel_labels(), self._kinds(), strict=True)
                for s in stats.get(kind, ["mean", "sd", "min", "max"])]  # fmt: skip


window = Window(size=2.0, step=1.0)
w = Flow(steps=[Select(placements=["kitchen", "kitchen_ap"])], window=window)(ds)
features = KindFeatures(channel_names=w.channel_names).fit(w.X)
pir, view = (w.channel_names.index(f"kitchen.{m}.value") for m in ("pir", "video_in_view"))
busy = np.flatnonzero((w.X[:, pir].max(axis=1) > 0) & (w.X[:, view].min(axis=1) > 0))[:3]  # someone moving there
pd.DataFrame(features.transform(w.X[busy]), columns=features.get_feature_names_out()).T.head(12)

# %% [markdown]
# ## 5 · Which sensors recognise which activities
#
# One flow per group of sensors, then the same windows (2 s, every second), the same features (`KindFeatures`) and
# the same model for each: a random forest of 200 trees with classes weighted by their inverse frequency, since the
# activities range from under a minute to an hour and a half of data. Evaluation is leave one recording out (each
# recording is one subject), and the score is macro F1 over the 20 activities. These are deliberately simple
# features: the point is the comparison, not the best score.

# %%
GROUPS = {
    "accelerometer": [Select(modalities=["acc"])],
    "RSSI": [Select(modalities=["rssi"])],
    "video": [Select(modalities=VIDEO), aspect],
    "PIR": [Select(modalities=["pir"])],
    "all together": [aspect],
}
WITH_ACC = {
    "accelerometer + RSSI": [Select(modalities=["acc", "rssi"])],
    "accelerometer + video": [Select(modalities=["acc", *VIDEO]), aspect],
    "accelerometer + PIR": [Select(modalities=["acc", "pir"])],
}
model = RandomForestClassifier(n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=0)


def evaluate(steps):
    windows = Flow(steps=steps, window=window)(ds)
    features = KindFeatures(channel_names=windows.channel_names)
    result = hd.fit_evaluate(windows, model, features=features, strategy="loso")
    f1 = result.report.across_folds["f1_macro"]
    row = {"windows": len(windows), "channels": len(windows.channels),
           "features": len(features.fit(windows.X[:1]).get_feature_names_out()),
           "macro F1": f1.mean, "sd": f1.std, "macro F1 (pooled)": result.pooled()["f1_macro"],
           "accuracy (pooled)": result.pooled()["accuracy"]}  # fmt: skip
    return result, row


def table(rows, name):
    return pd.DataFrame(rows).T.astype({"windows": int, "channels": int, "features": int}).rename_axis(name)


activity, rows = {}, {}
for name, steps in {**GROUPS, **WITH_ACC}.items():
    activity[name], rows[name] = evaluate(steps)
table(rows, "activity")

# %%
viz.plot_comparison(activity, "f1_macro")
plt.show()

# %% [markdown]
# With these features no sensor gets far on its own: the accelerometer, RSSI and video each reach a macro F1
# between 0.15 and 0.18, and PIR alone (0.041) hardly tells the activities apart. All of them together reach
# 0.272. Every sensor adds something to the accelerometer: RSSI the most (from 0.152 to 0.247), then video (0.237),
# and PIR a little (0.161). Pooled accuracy, which standing dominates, is 0.314 for the accelerometer and 0.565
# for all the sensors. With ten recordings the spread between folds (a standard deviation of up to 0.071) is large
# next to some of these differences.
#
# Which activities does each sensor help with? Adding it to the accelerometer, per activity (pooled F1 over all
# recordings):

# %%
fig, axes = plt.subplots(1, 3, figsize=(17, 7.5), layout="constrained")
for ax, name in zip(axes, WITH_ACC, strict=True):
    added = name.split(" + ")[1]
    viz.plot_class_delta(activity["accelerometer"], activity[name], metric="f1",
                         labels=("accelerometer only", f"{added} added"), ax=ax)  # fmt: skip
limit = max(abs(x) for ax in axes for x in ax.get_xlim())
for ax in axes:
    ax.set_xlim(-limit, limit)  # one scale for the three panels
plt.show()

# %% [markdown]
# RSSI helps most on the stairs (+0.38 going up, +0.30 going down), where the wearable moves between floors and
# their access points, and with sitting (+0.33) and standing (+0.24). Video helps the postures that a box's shape
# shows, sitting (+0.32), standing (+0.20) and lying (+0.16), and also stairs down (+0.25). PIR changes every
# activity's F1 by less than 0.06. The losses are at most 0.07, and all those over 0.01 are in classes with 3.1
# minutes of data or less (jumping, kneeling, kneeling down and getting up again, bending forward, stairs down).
#
# ## 6 · A second task: which room?
#
# SPHERE also records which room the participant is in, as the task `location` (nine rooms). `Task(name="location")`
# at the start of a flow makes it the target: windows are kept and labelled by room. RSSI follows the room closely;
# here is the same stretch of the first recording with the rooms underneath:

# %%
rssi = [c.name for c in ds.channels if c.modality == "rssi"]
viz.plot_session(ds.task("location"), 0, channels=rssi, subplots=None, start=300, duration=300)
plt.show()

# %% [markdown]
# The same groups, flows and model, with the room as the target:

# %%
location, rows = {}, {}
for name, steps in GROUPS.items():
    location[name], rows[name] = evaluate([Task(name="location"), *steps])
table(rows, "location")

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 3.6), layout="constrained")
viz.plot_comparison({name: activity[name] for name in GROUPS}, "f1_macro", ax=axes[0])
title(axes[0], "activity (20 classes)")
viz.plot_comparison(location, "f1_macro", ax=axes[1])
title(axes[1], "location (9 rooms)")
for ax in axes:
    ax.set_xlim(0, 1.05)
plt.show()

# %% [markdown]
# Per room (pooled F1):

# %%
pd.DataFrame({name: r.per_class()["f1"] for name, r in location.items()}).rename_axis("F1, location")

# %% [markdown]
# The ranking turns around. RSSI, no better than the accelerometer at activities, finds the room with a macro F1
# of 0.746 on its own (accuracy 0.887): almost perfectly in the kitchen and living room (0.984 and 0.972), which
# have access points, and worst on the stairs and in bedroom 1 (0.528 and 0.581). The motion sensors (0.404)
# recognise the bedrooms, bathroom and toilet moderately (0.54 to 0.62) but hardly the hall or the study, and the
# cameras (0.270) do well only in the three rooms they are in (0.59 to 0.85). Together the sensors reach 0.835,
# better than RSSI alone in every room except the kitchen (the same) and the study (0.172 against 0.667): the
# study has the least data, 52 windows, and the combined model takes 38 of them for the hall. The accelerometer
# alone reaches 0.208.
#
# So the registered sensors make the room task possible, and they help with the activities too, with the
# simplest features. This is a proof of concept: a stronger model would use features made for each sensor, and the
# order of the windows in time (notebook 07).
#
# ## Summary
#
# | to | do |
# | --- | --- |
# | declare a new kind of sensor | `register_modality(name, unit, kind=..., description=...)`, where it is defined |
# | place sensors off the body | `register_site(name, description=...)`; `on_body=True` for a body site with sides |
# | write a dataset with them | channels `<site>.<modality>.<axis>` in `DatasetInfo`; finite values, absence encoded |
# | select them | `Select(modalities=[...])`, `Select(placements=[...])`, as for built-in ones |
# | transform them | `Apply(function="module:fn")`, or a `Step` subclass; check `ChannelSpec.kind` |
# | extract features | a `WindowFeatures` subclass; it works with `fit_evaluate` like the built-in extractors |
# | predict another label | `Task(name="location")` in the flow, or `windows.task("location")` |
#
# Value transforms (filters, normalisation, clipping) skip binary channels unless their modality is named, and
# resampling keeps them 0 or 1.
