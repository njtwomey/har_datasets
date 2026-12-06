# %% [markdown]
# # 01 · Datasets
#
# This notebook is a first look at the data: which datasets are available, what one looks like once loaded,
# and how its signals and labels line up in time.
#
# Every dataset is converted to the same shape: continuous **sessions** (one subject, one uninterrupted
# recording), channels named `<placement>.<modality>.<axis>` in SI units, and labels from one shared activity
# vocabulary.
#
# **Before you start:** `uv sync --group notebooks`, and prepare the datasets used here once with
# `uv run har prepare uci_har mhealth` (later loads read the local copy). Plots come from `har_datasets.viz`.

# %%
import os
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")  # keep the tutorial output readable (set before importing the libraries)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import har_datasets as hd
from har_datasets import viz  # plotting helpers (the `viz` extra: matplotlib)

# The default data location (./.data_caches) is relative to the working directory: run from the repo root.
while not Path("pyproject.toml").exists() and Path.cwd() != Path.cwd().parent:
    os.chdir("..")

pd.set_option("display.precision", 3)
plt.rcParams["figure.dpi"] = 100

# %% [markdown]
# ## The catalogue
#
# Datasets are registered by name. `hd.get_info` returns a dataset's metadata without loading (or
# downloading) any data, so it is cheap to build an overview of everything.

# %%
rows = []
for name in hd.list_datasets():
    info = hd.get_info(name)
    rows.append({
        "dataset": name,
        "year": info.year,
        "subjects": info.n_subjects,
        "rate (Hz)": info.fs,
        "placements": ", ".join(info.placements),
        "modalities": ", ".join(info.modalities),
        "activities": len(info.activities),
    })
catalogue = pd.DataFrame(rows).set_index("dataset")
catalogue

# %% [markdown]
# ## Load a dataset
#
# `hd.load(name)` returns a `HARDataset`. The first call downloads, verifies and converts the dataset; after
# that it reads the processed copy, which takes well under a second for the smaller datasets.
#
# We use **UCI-HAR** (the HAPT release): 30 people with a smartphone on the waist, following a scripted
# routine of six activities and the postural transitions between them.

# %%
ds = hd.load("uci_har")
ds

# %% [markdown]
# ### Metadata
#
# `ds.info` is a typed `DatasetInfo` record: who made the dataset, where it came from, its license, the
# native sampling rate, the channels, the label mapping and any notes on data quality.

# %%
info = ds.info
pd.Series({
    "title": info.title,
    "authors": info.authors,
    "year": info.year,
    "license": info.license,
    "sampling rate (Hz)": info.fs,
    "subjects": info.n_subjects,
    "placements": ", ".join(info.placements),
    "modalities": ", ".join(info.modalities),
}).to_frame("value")

# %%
import textwrap

print(textwrap.fill(info.description, 110))
print()
print(textwrap.fill(info.notes, 110))

# %% [markdown]
# ### Channels
#
# Each channel says where the sensor was worn (`placement`), what it measures (`modality`), which axis it is
# and its unit. These fields are what flow steps such as `Select(modalities=["acc"])` match on.

# %%
pd.DataFrame([{"name": c.name, **c.model_dump()} for c in ds.channels]).set_index("name")

# %% [markdown]
# ### Labels
#
# Native labels are mapped to canonical activity names. Each canonical activity also belongs to a coarse
# group, which helps when comparing datasets that label things at different levels of detail.

# %%
from har_datasets.core.activities import activity_group

labels = pd.DataFrame({
    "native label": list(info.labels),
    "activity": list(info.labels.values()),
    "coarse group": [activity_group(a) if a else None for a in info.labels.values()],
})
labels.fillna("(unlabelled)").set_index("native label")

# %% [markdown]
# ## Sessions and subjects
#
# A session is one continuous recording of one subject. In UCI-HAR each subject did the routine twice (subject
# 10 three times), and each run is a session. Session-level metadata (here the experiment number) is kept in
# `session.meta`. Samples with no annotation have label code `-1`.

# %%
sessions = pd.DataFrame([
    {
        "subject": s.subject,
        **s.meta,
        "samples": len(s),
        "minutes": len(s) / ds.fs / 60,
        "labelled (%)": 100 * (s.labels >= 0).mean(),
    }
    for s in ds.sessions
])
print(f"{len(ds.sessions)} sessions from {len(ds.subjects)} subjects, {ds.duration_hours:.1f} hours in total")
sessions.head(6)

# %% [markdown]
# `ds.summary()` gives the time (seconds) per subject and activity, with unlabelled time in its own column. The
# dataset also carries the authors' own train/test split, listed by test subject.

# %%
print("predefined test subjects:", ", ".join(ds.splits["default"]))
ds.summary().head(5).round(0)

# %% [markdown]
# ## Class balance
#
# `viz.plot_class_durations` shows the labelled time per class (unlabelled time in grey). The six basic
# activities have similar amounts of data; the transitions last a few seconds each, so they are much rarer.
# Keep this in mind when reading accuracy figures later: a model can ignore the transitions and still score
# well.

# %%
viz.plot_class_durations(ds, unit="min")
plt.show()

# %% [markdown]
# ## Signals over time
#
# `viz.plot_session` draws the signals of one session above its activity timeline. Here are the first six
# minutes of the first session's accelerometer. Even by eye you can tell the postures apart: the signal is
# flat but at different levels, because gravity falls on different axes depending on how the phone is oriented.
# Walking and the stairs show regular oscillations. Each class keeps the same colour in every `viz` plot
# (past eight classes the colours repeat with a hatch texture).

# %%
acc = [c for c in ds.channel_names if ".acc." in c]
viz.plot_session(ds, 0, channels=acc, duration=360)
plt.show()

# %% [markdown]
# Without `channels`, it draws every channel, one subplot per sensor, so the accelerometer and the gyroscope
# share one timeline. Each subplot is titled with what its lines have in common, and each line is labelled with the
# rest of its name.

# %%
viz.plot_session(ds, 0, duration=360)
plt.show()

# %% [markdown]
# `subplots` chooses how channels are grouped, by their name `<placement>.<modality>.<axis>`:
#
# * `"sensor"` (the default): one subplot per placement and modality, e.g. `waist.acc`;
# * `"modality"`: one per modality, with every placement together;
# * `"placement"`: one per placement, with every modality together;
# * `"channel"`: one per channel;
# * `None`: everything on one plot.
#
# The building blocks, `viz.plot_signals` and `viz.plot_labels`, take an `ax=` argument, so you can also lay out
# your own figure.

# %% [markdown]
# Zooming in on ten seconds of walking shows individual steps: one peak in the vertical (x) acceleration per
# step, roughly two per second.

# %%
viz.plot_session(ds, 0, channels=acc, start=150, duration=10)
plt.show()

# %% [markdown]
# ## A table view
#
# `to_frame()` turns a dataset into a long pandas DataFrame with one row per sample, handy for ad-hoc
# analysis (unlabelled samples have a missing activity). It is large for whole datasets, so here we take one
# subject first with `filter`.

# %%
frame = ds.filter(subjects=["1"]).to_frame()
print(frame.shape)
frame.head()

# %%
frame.groupby("activity", observed=True)[acc].mean().round(2)

# %% [markdown]
# The mean acceleration per activity confirms what the plot showed: when standing, sitting or walking,
# gravity (about 9.8 m/s²) falls almost entirely on the x axis, so x points roughly up. When lying it moves
# to y and z.
#
# ## A second dataset: more sensors
#
# MHEALTH has three body-worn units (chest, left ankle, right wrist) and more modalities, including a
# two-lead ECG. The same API applies; only the channel list is longer.

# %%
mh = hd.load("mhealth")
print(mh)
pd.crosstab(
    pd.Series([c.placement for c in mh.channels], name="placement"),
    pd.Series([c.modality for c in mh.channels], name="modality"),
)

# %%
viz.plot_class_durations(mh, unit="min")
plt.show()

# %% [markdown]
# MHEALTH is balanced by design (about one minute per activity per subject, except jumping), and most of each
# recording is unlabelled time between the activities. Below, the ankle accelerometer at the start of subject 1's
# running segment; the movement starts a few seconds before the annotation does. The flat bottoms are real: the
# sensor saturates during vigorous movement, as the dataset's `info.notes` warn.

# %%
running = mh.classes.index("running")
start = np.flatnonzero(mh.sessions[0].labels == running)[0] / mh.fs
ankle = ["ankle_left.acc.x", "ankle_left.acc.y", "ankle_left.acc.z"]
viz.plot_session(mh, 0, channels=ankle, start=start - 5, duration=15)
plt.show()

# %% [markdown]
# MHEALTH has sensors at three placements. With `subplots="modality"`, each modality gets one subplot with every
# placement in it: colour marks the placement and line style the axis (x solid, y dashed, z dotted).

# %%
viz.plot_session(mh, 0, subplots="modality", start=start - 5, duration=10)
plt.show()

# %% [markdown]
# **Next:** [02_flows_and_filters](02_flows_and_filters.ipynb) turns these continuous signals into model-ready
# windows.
