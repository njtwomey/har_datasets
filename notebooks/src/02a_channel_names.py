# %% [markdown]
# # 02a · Channel names
#
# Every channel has a name, `<placement>.<modality>.<axis>`, such as `wrist_right.acc.x`. Steps select channels by
# it, derived channels get names from it, and features, plots and reports carry it along. This notebook shows where
# names come from, what each step of a flow does to them, how to name new channels yourself, and how to check what
# a whole flow produced.

# %%
import os
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")  # keep the tutorial output readable (set before importing the libraries)

import matplotlib.pyplot as plt
import pandas as pd

import har_datasets as hd
from har_datasets import viz
from har_datasets.core.activities import ACTIVITIES
from har_datasets.core.vocabulary import MODALITIES, SIDES, SITES
from har_datasets.flows import (
    AddJerk,
    AddMagnitude,
    AddTilt,
    Exclude,
    Flow,
    Highpass,
    Lowpass,
    Normalise,
    Rename,
    Resample,
    Select,
    SeparateGravity,
    Union,
    VerticalHorizontal,
    Window,
)

# The default data location (./.data_caches) is relative to the working directory: run from the repo root.
while not Path("pyproject.toml").exists() and Path.cwd() != Path.cwd().parent:
    os.chdir("..")

pd.set_option("display.precision", 3)
pd.set_option("display.max_colwidth", 120)
plt.rcParams["figure.dpi"] = 100

# %% [markdown]
# ## The three parts
#
# MHEALTH has sensors on the chest, the left ankle and the right wrist. Each channel is a `ChannelSpec`:
#
# * **placement**: a body **site**, optionally with a **side** (`chest`, `ankle_left`, `wrist_right`);
# * **modality**: what was measured (`acc`, `gyro`, `mag`, `ecg`, ...), each with a canonical unit;
# * **axis**: `x`, `y`, `z` for tri-axial sensors, or another name (`lead1` and `lead2` for the ECG).

# %%
ds = hd.load("mhealth")
channels = pd.DataFrame(
    [{"name": c.name, "placement": c.placement, "site": c.site, "side": c.side, "modality": c.modality,
      "axis": c.axis, "unit": c.unit} for c in ds.channels]
)  # fmt: skip
channels

# %% [markdown]
# Placements and modalities come from shared vocabularies, so datasets can be compared and pooled: a `wrist`
# accelerometer is called the same in every dataset. Names are checked when a dataset is built: an unknown site
# or modality is an error.

# %%
print("sites:", ", ".join(sorted(SITES)))
print("sides:", ", ".join(sorted(SIDES)))
pd.Series(MODALITIES, name="unit").rename_axis("modality").to_frame().T

# %% [markdown]
# ## Selecting by the parts
#
# `Select` keeps channels matching every criterion given, `Exclude` drops them. A **site** matches every side
# (`wrist` matches `wrist_left` and `wrist_right`); a **placement** matches exactly.

# %%
for step in [
    Select(sites=["wrist"]),
    Select(modalities=["gyro"], axes=["x"]),
    Select(placements=["chest"], modalities=["acc", "ecg"]),
    Exclude(modalities=["mag", "ecg"]),
]:
    print(f"{step!r:60} -> {', '.join(step(ds).channel_names)}")

# %% [markdown]
# ## What each step does to the names
#
# A step does one of five things to the channel names, and its docstring says which under *Channels*:
#
# * **keeps them** and changes the values (`Resample`, the filters, `Normalise`, `Clip`). A name says what a signal
#   *is*; how it was processed is recorded in the flow, which is kept with the windows and every result;
# * **keeps or drops channels** (`Select`, `Exclude`);
# * **adds axes** to a sensor (`AddMagnitude`, `AddJerk`, `VerticalHorizontal`);
# * **adds or replaces modalities** (`SeparateGravity`, `AddTilt`);
# * **renames** (`Rename`).
#
# Here every step is applied to the same input, the right wrist's accelerometer and gyroscope:

# %%
def brief(names):
    """Channel names with the axes of each sensor gathered: wrist_right.acc.{x,y,z}."""
    sensors = {}
    for name in names:
        sensor, axis = name.rsplit(".", 1)
        sensors.setdefault(sensor, []).append(axis)
    return ", ".join(f"{s}.{{{','.join(a)}}}" if len(a) > 1 else f"{s}.{a[0]}" for s, a in sensors.items()) or "-"


wrist = Select(placements=["wrist_right"], modalities=["acc", "gyro"])(ds)
print("input:", brief(wrist.channel_names))

STEPS = {
    "Resample(fs=25)": Resample(fs=25),
    "Lowpass(cutoff=10)": Lowpass(cutoff=10),
    "Normalise()": Normalise(),
    'Exclude(axes=["z"])': Exclude(axes=["z"]),
    'Rename({"wrist_right.gyro.x": "wrist_left.gyro.x"})': Rename(mapping={"wrist_right.gyro.x": "wrist_left.gyro.x"}),
    "SeparateGravity()": SeparateGravity(),
    'AddMagnitude(modalities=["acc", "gyro"])': AddMagnitude(modalities=["acc", "gyro"]),
    'AddJerk(modalities=["acc"])': AddJerk(modalities=["acc"]),
    "VerticalHorizontal()": VerticalHorizontal(),
    "AddTilt()": AddTilt(),
}
rows = {}
for label, step in STEPS.items():
    after = step(wrist).channel_names
    rows[label] = {
        "added": brief([c for c in after if c not in wrist.channel_names]),
        "removed": brief([c for c in wrist.channel_names if c not in after]),
    }
pd.DataFrame(rows).T.rename_axis("step")

# %% [markdown]
# The docstrings say the same, with an example:

# %%
print(AddMagnitude.__doc__)

# %% [markdown]
# ## Tracing a flow
#
# In a flow, each step works on the previous step's output, so names build up. `flow.trace(ds)` runs the steps and
# lists, for each, the channels it added and removed, with the sampling rate and the number of sessions after it.
# Here is the flow of notebook 02 with jerk channels added at the end (`brief` gathers each sensor's axes, to keep
# the table narrow; `trace` itself returns lists of names):

# %%
flow = Flow(
    steps=[
        Select(sites=["wrist", "ankle"], modalities=["acc", "gyro"]),
        Lowpass(cutoff=10),
        Resample(fs=25),
        SeparateGravity(),
        AddMagnitude(modalities=["acc_body", "gyro"]),
        AddJerk(modalities=["acc_body"]),
    ],
    window=Window(size=2.56, step=1.28),
)
trace = flow.trace(ds)
trace.assign(added=trace["added"].map(brief), removed=trace["removed"].map(brief))

# %% [markdown]
# Order matters. `AddJerk` differentiates every `acc_body` channel, and by then `AddMagnitude` has added
# `acc_body.norm`, so the flow also gets `acc_body.dnorm`, the jerk of the magnitude. Swap the two steps and it
# does not. The trace shows that at a glance; for a step written as a function (`Apply`), it is the only way to
# see what it did.
#
# ## Naming new channels
#
# The steps that change values in place (`Lowpass`, `Highpass`, `Bandpass`, `MedianFilter`, `Detrend`,
# `Normalise`, `Clip`) take `into`: the output goes to **new channels** of that modality and the input is kept.
# That is how to have a raw and a processed version of the same signal side by side:

# %%
smooth = Lowpass(cutoff=1, modalities=["acc"], into="acc_lp")(wrist)
print(", ".join(smooth.channel_names))

start = 60 * 9.6  # in the middle of a walk
viz.plot_session(smooth, 0, channels=["wrist_right.acc.x", "wrist_right.acc_lp.x"], subplots=None, start=start,
                 duration=8)  # fmt: skip
plt.show()

# %% [markdown]
# A modality name is one of the vocabulary's, or one of them followed by `_<suffix>` (`acc_lp`, `gyro_band`). The
# new channels keep the unit of their input. `{modality}` in `into` stands for each channel's own modality, so one
# step can name the outputs of several modalities:

# %%
both = Highpass(cutoff=0.5, modalities=["acc", "gyro"], into="{modality}_hp")(wrist)
print(", ".join(both.channel_names))
for bad in [Lowpass(cutoff=1, modalities=["acc"], into="smooth"), Lowpass(cutoff=1, modalities=["acc"], into="acc")]:
    try:
        bad(wrist)
    except ValueError as e:
        print(e)

# %% [markdown]
# The first name is not a modality. The second error is the one `into` exists to avoid: writing a filtered copy
# under the input's own name would give two channels called `wrist_right.acc.x`.
#
# `SeparateGravity` names its two outputs with `body` and `gravity` (by default `acc_body` and `acc_grav`). In a
# `Union`, each branch starts from the same input and their channels are put side by side, so the names must not
# collide:

# %%
print(", ".join(SeparateGravity(body="acc_dynamic", gravity="acc_static")(wrist).channel_names))

union = Union(branches=[
    [Select(modalities=["gyro"])],
    [Select(modalities=["acc"]), Lowpass(cutoff=1, into="acc_lp")],
])  # fmt: skip
print(", ".join(union(wrist).channel_names))

# %% [markdown]
# `Rename` is for the rest: one-off renames, or making two datasets agree (one calls a placement `hip_right`, the
# other `waist`). It takes full names and checks the new ones like any other.
#
# None of the new options changes the cache key of a step that does not use them, so results cached before they
# existed are still found.
#
# ## Names travel
#
# Windows keep the channel names, features are named after them (`<extractor>__<channel>__<feature>`), and plots
# label lines with them. A pool (notebook 09) renames subjects instead, to `<dataset>:<subject>`, so subjects of
# different datasets never collide.

# %%
windows = flow(ds)
F, names = hd.features.compute_features(windows[:5], "statistical")
print(len(windows.channel_names), "channels ->", len(names), "statistical features, e.g.")
print("\n".join(names[:3] + [n for n in names if "dnorm" in n][:2]))

# %% [markdown]
# ## Labels have names too
#
# Activities are named separately from channels. Every dataset maps its **native** labels (MHEALTH numbers its
# activities) to a shared vocabulary of **activities**, and each activity belongs to one coarse **group**.
# `Relabel()` maps activities to their groups, which is how datasets with different activity lists are compared.
# `arms_frontal_elevation`, used in notebook 02 for the gravity plot, is one of MHEALTH's activities:

# %%
pd.DataFrame(
    [{"native": native, "activity": activity or "(unlabelled)", "group": ACTIVITIES[activity] if activity else ""}
     for native, activity in ds.info.labels.items()]
).set_index("native")  # fmt: skip

# %% [markdown]
# ## Summary
#
# * A channel is `<placement>.<modality>.<axis>`; placements and modalities come from shared vocabularies.
# * `Select` and `Exclude` pick channels by site, placement, modality, axis or name.
# * Steps keep names when they change values, add axes (`norm`, `dx`, `vertical`), or add modalities
#   (`acc_body`, `acc_grav`, `tilt`). Each step's docstring says which, under *Channels*.
# * `into` writes a step's output to new channels (`acc_lp`, `{modality}_hp`) and keeps the input;
#   `SeparateGravity` takes `body` and `gravity`.
# * `flow.trace(ds)` shows what every step of a flow added and removed.
# * **Next:** [03_features](03_features.ipynb) turns windows into feature vectors.
