# %% [markdown]
# # 02 · Flows and filters
#
# A **flow** describes preprocessing as a list of **steps**, each a `HARDataset -> HARDataset` function, followed
# by a **window** that cuts the continuous sessions into fixed-length examples. Each step is a small, frozen
# pydantic model, so a flow is plain data: you can print it, save it as JSON, compare two flows, and use it
# as a cache key.
#
# This notebook applies the common steps one at a time to MHEALTH (chest, ankle and wrist sensors) and shows
# what each one does to the signal, then puts them together.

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

# %%
from scipy.signal import welch

from har_datasets.flows import (
    FLOWS,
    AddMagnitude,
    Bandpass,
    Flow,
    Highpass,
    Lowpass,
    Normalise,
    Resample,
    Select,
    SeparateGravity,
    Ticker,
    Window,
    get_flow,
)
from har_datasets.viz.style import INK, SERIES  # the shared colours, for the few custom plots below

GREY = "#9c9c9c"  # "before" lines
ds = hd.load("mhealth")
ds

# %% [markdown]
# Two small helpers: find when an activity starts in a session, and cut out a stretch of one channel.

# %%
SESSION = 0  # the first session (subject 1)


def find(dataset: hd.HARDataset, activity: str, session: int = SESSION) -> float:
    """Start time (s) of the first stretch of an activity in a session."""
    labels = dataset.sessions[session].labels
    return float(np.flatnonzero(labels == dataset.classes.index(activity))[0] / dataset.fs)


def stretch(
    dataset: hd.HARDataset, channel: str, start: float, seconds: float, session: int = SESSION
) -> tuple[np.ndarray, np.ndarray]:
    """Time stamps (s) and values of one channel over [start, start + seconds)."""
    a = round(start * dataset.fs)
    b = a + round(seconds * dataset.fs)
    j = dataset.channel_names.index(channel)
    return np.arange(a, b) / dataset.fs, dataset.sessions[session].data[a:b, j]

# %% [markdown]
# ## Select: choose channels
#
# `Select` keeps the channels that match every criterion given: `sites` (body site, ignoring side),
# `placements`, `modalities`, `axes` or explicit `channels`. Calling a step on a dataset applies it.

# %%
wrist_acc = Select(sites=["wrist"], modalities=["acc"])
print(repr(wrist_acc))
print(wrist_acc.model_dump_json(exclude_none=True))
print(wrist_acc(ds).channel_names)
print(Select(modalities=["gyro"], axes=["x"])(ds).channel_names)

# %% [markdown]
# ## Resample: change the sampling rate
#
# `Resample` uses polyphase filtering, which removes frequencies the new rate cannot represent before
# decimating. Labels take the nearest original sample. Below, two seconds of running at the chest, at the
# native 50 Hz and at 20 Hz: the slower signal keeps the overall shape but loses the sharpest peaks.

# %%
chest = Select(placements=["chest"], modalities=["acc"])(ds)
slow = Resample(fs=20)(chest)
print(chest, slow, sep="\n")

start = find(chest, "running") + 10
fig, ax = plt.subplots(figsize=(9, 3.2), layout="constrained")
for d, colour, size, label in [(chest, GREY, 3, "50 Hz (original)"), (slow, SERIES[0], 5, "20 Hz (resampled)")]:
    t, y = stretch(d, "chest.acc.x", start, 2)
    ax.plot(t, y, color=colour, marker="o", markersize=size, lw=1.2, label=label)
ax.set_xlabel("time (s)")
ax.set_ylabel("acceleration (m/s²)")
ax.set_title("Chest acceleration (x, vertical) while running", loc="left")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
viz.style_axes(ax)
plt.show()

# %% [markdown]
# ## Lowpass, Highpass, Bandpass: keep part of the spectrum
#
# These are zero-phase Butterworth filters (run forwards and backwards, so nothing is shifted in time).
#
# * `Lowpass(cutoff=3)` keeps the slow part: posture and the main rhythm of walking, without the jitter.
# * `Highpass(cutoff=0.5)` removes the slow part, including the constant pull of gravity, so the signal
#   is centred on zero.
# * `Bandpass(low=0.5, high=3)` keeps only the band in between, roughly the step frequency.
#
# On the left, six seconds of walking before (grey) and after (blue). On the right the same signal's power
# spectrum (Welch estimate over 30 s), with the kept band shaded.

# %%
filters = {
    "Lowpass(cutoff=3)": (Lowpass(cutoff=3), (0, 3)),
    "Highpass(cutoff=0.5)": (Highpass(cutoff=0.5), (0.5, 25)),
    "Bandpass(low=0.5, high=3)": (Bandpass(low=0.5, high=3), (0.5, 3)),
}
channel = "chest.acc.x"
walk = find(chest, "walking") + 10
t, before = stretch(chest, channel, walk, 6)
freqs, psd_before = welch(stretch(chest, channel, walk, 30)[1], fs=chest.fs, nperseg=512)

fig, axes = plt.subplots(3, 2, figsize=(11, 7.5), sharex="col", width_ratios=[1.7, 1], layout="constrained")
for (name, (step, band)), (ax_t, ax_f) in zip(filters.items(), axes, strict=True):
    filtered = step(chest)
    ax_t.plot(t, before, color=GREY, lw=1, label="before")
    ax_t.plot(t, stretch(filtered, channel, walk, 6)[1], color=SERIES[0], lw=1.5, label="after")
    ax_t.set_title(name, loc="left")
    ax_t.set_ylabel("m/s²")
    _, psd_after = welch(stretch(filtered, channel, walk, 30)[1], fs=filtered.fs, nperseg=512)
    ax_f.axvspan(*band, color="#eef4fc", lw=0)
    ax_f.semilogy(freqs, psd_before, color=GREY, lw=1)
    ax_f.semilogy(freqs, psd_after, color=SERIES[0], lw=1.5)
    ax_f.set_ylim(1e-6, None)
    ax_f.set_ylabel("PSD ((m/s²)²/Hz)")
    viz.style_axes(ax_t)
    viz.style_axes(ax_f)
axes[0, 1].legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right", frameon=False)
axes[-1, 0].set_xlabel("time (s)")
axes[-1, 1].set_xlabel("frequency (Hz)")
axes[-1, 1].set_xlim(0, 10)
fig.suptitle("Chest acceleration (x) while walking: time domain (left) and spectrum (right)", x=0.01, ha="left")
plt.show()

# %% [markdown]
# ## SeparateGravity: body motion vs orientation
#
# An accelerometer measures gravity plus the body's own acceleration. `SeparateGravity` splits each
# accelerometer into two modalities: `acc_grav` (a 0.3 Hz low-pass, which follows the sensor's orientation)
# and `acc_body` (the rest). Here the right wrist during repeated arm raises: the gravity part moves slowly
# as the arm tilts, while the body part carries the quick movement. The split is a simple filter, so fast
# rotations leak some orientation change into the body part.

# %%
wrist = wrist_acc(ds)
parts = SeparateGravity(cutoff=0.3)(wrist)
print(parts.channel_names)

start = find(parts, "arms_frontal_elevation")
t, measured = stretch(wrist, "wrist_right.acc.y", start, 30)
fig, axes = plt.subplots(2, 1, figsize=(10, 4.8), sharex=True, layout="constrained")
axes[0].plot(t, measured, color=GREY, lw=1, label="measured (acc)")
gravity = stretch(parts, "wrist_right.acc_grav.y", start, 30)[1]
body = stretch(parts, "wrist_right.acc_body.y", start, 30)[1]
axes[0].plot(t, gravity, color=SERIES[0], lw=2, label="gravity (acc_grav)")
axes[1].plot(t, body, color=SERIES[1], lw=1.2, label="body (acc_body)")
for ax in axes:
    ax.set_ylabel("m/s²")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    viz.style_axes(ax)
axes[1].set_xlabel("time (s)")
axes[0].set_title("Right wrist acceleration (y) during arm raises", loc="left")
plt.show()

# %% [markdown]
# ## AddMagnitude: an orientation-free channel
#
# The three axes depend on how the sensor sits on the body; their vector length does not. `AddMagnitude`
# appends one `<placement>.<modality>.norm` channel per tri-axial sensor. `viz.plot_signals` draws any
# channels of a dataset, including derived ones.

# %%
with_norm = AddMagnitude(modalities=["acc"])(wrist)
print(with_norm.channel_names)
start = find(with_norm, "walking") + 10
viz.plot_signals(with_norm, SESSION, channels=with_norm.channel_names, start=start, duration=5)
plt.show()

# %% [markdown]
# ## Normalise: put channels on a common scale
#
# Accelerometers (m/s²) and gyroscopes (rad/s) have very different ranges, and so do different people.
# `Normalise` rescales each channel per session (or per subject): `zscore` (mean 0, standard deviation 1),
# `robust` (median and interquartile range) or `minmax`. The box plots show each ankle channel's spread in
# the first session, before and after.

# %%
ankle = Select(placements=["ankle_left"], modalities=["acc", "gyro"])(ds)
scaled = Normalise(method="zscore", scope="session")(ankle)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), layout="constrained")
panels = [(ankle, "before", "value (m/s² or rad/s)"), (scaled, "after Normalise()", "z-score")]
for ax, (d, title, unit) in zip(axes, panels, strict=True):
    data = d.sessions[SESSION].data
    names = [n.removeprefix("ankle_left.") for n in d.channel_names]
    ax.boxplot(
        [data[:, j] for j in range(data.shape[1])], showfliers=False, patch_artist=True, widths=0.6,
        boxprops={"facecolor": "#cce3fd", "edgecolor": SERIES[0]}, medianprops={"color": INK, "linewidth": 2},
    )
    ax.set_xticks(range(1, len(names) + 1), names, rotation=30)
    ax.set_title(title, loc="left")
    ax.set_ylabel(unit)
    viz.style_axes(ax)
fig.suptitle("Left ankle channels, first session (whiskers at 1.5 × IQR, outliers hidden)", x=0.01, ha="left")
plt.show()

# %% [markdown]
# ## Window: cut sessions into examples
#
# `Window(size=2.56, step=1.28)` cuts 2.56 s windows, starting a new one every 1.28 s (so consecutive windows
# overlap by half). Windows never cross session boundaries. Each window is labelled with its most common
# sample label (a tie goes to the label at the window's centre), and windows that are mostly unlabelled are
# dropped. The result is a `Windows` object whose `X` has shape `(windows, channels, time)`.
#
# The figure shows the end of a walking bout: the signal and its activity timeline from `viz`, and between
# them one bar per window (on two rows, because they overlap). Kept windows are filled; the hollow ones were
# dropped because they are mostly unlabelled.

# %%
window = Window(size=2.56, step=1.28)
w = window(wrist)
print(w)
print("X:", w.X.shape, " y:", w.y[:3], " subjects:", w.subjects[:3], " start (s):", w.start[:3])

everything = hd.make_windows(wrist, size=2.56, step=1.28, keep_unlabelled=True)  # for comparison
t0 = find(wrist, "walking") + 45
duration = 25
fig, (top, bars, strip) = plt.subplots(
    3, 1, figsize=(10, 4.8), sharex=True, height_ratios=[3, 1.3, 0.7], layout="constrained"
)
viz.plot_signals(wrist, SESSION, channels=["wrist_right.acc.y"], start=t0, duration=duration, ax=top)
viz.plot_labels(wrist, SESSION, start=t0, duration=duration, ax=strip)
top.set_xlabel("")
styles = viz.class_styles(wrist.classes)  # the colour (and hatch) viz gives each class
in_view = (everything.sessions == SESSION) & (everything.start >= t0)
in_view &= everything.start + window.size <= t0 + duration
for i, (s, label) in enumerate(zip(everything.start[in_view], everything.y[in_view], strict=True)):
    if label:  # kept: drawn like its class in the timeline below
        style = {"facecolor": styles[label].colour, "hatch": styles[label].hatch, "edgecolor": "white"}
    else:  # dropped: hollow
        style = {"facecolor": "none", "edgecolor": GREY}
    bars.broken_barh([(s + 0.04, window.size - 0.08)], (i % 2, 0.75), **style)
bars.set_yticks([])
viz.style_axes(bars, grid=None)
bars.set_ylabel("windows")
plt.show()

# %% [markdown]
# `viz.plot_window` draws a single window (one row of `X`); it is most useful for the multi-scale windows of
# notebook 05.

# %%
viz.plot_window(w, int(np.flatnonzero(w.y == "walking")[10]))
plt.show()

# %% [markdown]
# `min_purity` drops windows whose label covers less than that fraction of the window, e.g. windows that
# straddle two activities. MHEALTH's activities are long bouts separated by unlabelled gaps, so only about 3%
# of the windows are mixed here; in free-living data the difference is much larger.

# %%
pd.Series({p: len(Window(size=2.56, step=1.28, min_purity=p)(wrist)) for p in [0.0, 0.5, 0.9, 1.0]},
          name="windows").rename_axis("min_purity").to_frame()

# %% [markdown]
# ## A full flow
#
# A `Flow` is the steps in order, then the window. Calling it on a dataset runs everything and returns
# `Windows`. This one keeps the wrist and ankle IMUs, removes noise above 10 Hz, resamples to 25 Hz,
# separates gravity and adds magnitude channels.

# %%
flow = Flow(
    description="Wrist + ankle IMU at 25 Hz with body / gravity split and magnitudes",
    steps=[
        Select(sites=["wrist", "ankle"], modalities=["acc", "gyro"]),
        Lowpass(cutoff=10),
        Resample(fs=25),
        SeparateGravity(),
        AddMagnitude(modalities=["acc_body", "gyro"]),
    ],
    window=Window(size=2.56, step=1.28),
)
windows = flow(ds)
print(windows)
print(len(windows.channel_names), "channels:", ", ".join(windows.channel_names))

# %% [markdown]
# Because a flow is data, it round-trips through JSON exactly. Save it next to your results, or write flows in
# config files.

# %%
print(flow.model_dump_json(indent=2, exclude_none=True))
Flow.model_validate_json(flow.model_dump_json()) == flow

# %% [markdown]
# ## Named flows
#
# A few standard flows are available by name with `get_flow`. Use one as it is, or as a starting point with
# `model_copy(update=...)`. Most end in a fixed-length `Window`; `multiscale` ends in a `Ticker`, which cuts
# windows of several lengths at once (see [05_multiscale](05_multiscale.ipynb)).

# %%
def describe(window: Window | Ticker) -> str:
    """One-line summary of a flow's windowing."""
    if isinstance(window, Ticker):
        return f"ticker every {window.every:g} s: " + " + ".join(s.name for s in window.scales)
    return f"{window.size:g} s every {window.step:g} s"


pd.DataFrame([
    {
        "flow": name,
        "steps": " → ".join(s.kind for s in f.steps),
        "windows": describe(f.window),
        "description": f.description,
    }
    for name, f in FLOWS.items()
]).set_index("flow")

# %%
standard = get_flow("standard")
print(standard(ds))
five_seconds = standard.model_copy(update={"window": Window(size=5.0, step=2.5)})
print(five_seconds(ds))

# %% [markdown]
# ## Caching
#
# Datasets loaded with `hd.load` carry a **fingerprint** (a hash of the dataset's name, builder version and
# source files). Each step derives its output's fingerprint from its input's fingerprint and its own JSON,
# so every intermediate result has a key that says exactly how it was made.

# %%
keys = flow.fingerprints(ds.fingerprint)
pd.DataFrame({
    "after": ["load", *[s.kind for s in flow.steps], "window"],
    "fingerprint": keys,
}).set_index("after")

# %% [markdown]
# Pass a `Cache` and results are stored under those keys: windows (and feature matrices) on disk,
# recent intermediate datasets in memory. The second call is a lookup. By default `hd.Cache()` stores
# under `$HAR_DATA_HOME/cache/flows`; here we use a throwaway directory so the notebook leaves nothing
# behind.

# %%
import shutil
import tempfile
import time


def timed(fn):
    """Run fn() and return (result, seconds taken)."""
    start = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - start


tmp = Path(tempfile.mkdtemp())
cache = hd.Cache(directory=tmp)
w1, first = timed(lambda: flow(ds, cache=cache))
w2, second = timed(lambda: flow(ds, cache=cache))
print(f"first call: {first:.2f} s   second call: {1000 * second:.2f} ms   same windows: {np.array_equal(w1.X, w2.X)}")
print("on disk:", sorted(p.relative_to(tmp).as_posix() for p in tmp.rglob("*.npz")))

# %% [markdown]
# Flows that share their first steps share those keys too, so a longer flow resumes from the longest
# prefix already computed. With logging on, the flow says what it reused:

# %%
hd.enable_logging("INFO")
extended = flow.model_copy(update={"steps": [*flow.steps, Normalise()]})
_, seconds = timed(lambda: extended(ds, cache=cache))
hd.disable_logging()
print(f"extended flow: {seconds:.2f} s (only Normalise and the windowing ran)")

# %% [markdown]
# A new `Cache` on the same directory (a new Python session, say) finds the windows on disk:

# %%
_, seconds = timed(lambda: flow(ds, cache=hd.Cache(directory=tmp)))
print(f"from disk: {1000 * seconds:.0f} ms")
shutil.rmtree(tmp)  # tidy up the throwaway cache

# %% [markdown]
# **Next:** [02a_channel_names](02a_channel_names.ipynb): where channel names come from, what each step does to them,
# and how to name new channels.
