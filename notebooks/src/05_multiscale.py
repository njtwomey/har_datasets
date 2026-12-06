# %% [markdown]
# # 05 · Multi-scale windows on a ticker
#
# Some things happen fast (a step takes half a second) and some slowly (sitting down, then staying seated for
# minutes). A single window length has to compromise. A **ticker** avoids the choice: a clock ticks at a fixed
# rate (say every second), and at every tick we cut **several windows of different lengths**, all anchored to
# that tick. By default they *end* at the tick, so the model sees the last 1 s, the last 5 s and the last 20 s:
# fast detail and slow context for the same moment, using only the past.
#
# The result is still one `Windows` object with one row per tick. `X` holds the scale used for the label
# (the shortest by default) and `views` holds the others, row-aligned with `X`.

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
# ## A multi-scale flow
#
# The `multiscale` preset keeps accelerometer and gyroscope at 50 Hz and ends in a `Ticker`: one tick per
# second, with three scales, 1 s, 5 s, and 20 s decimated to 10 Hz (slow context does not need 50 samples a
# second). Writing the same ticker by hand shows the parts: plain numbers are window lengths in seconds, and
# `Scale` adds a sampling rate.

# %%
from har_datasets.flows import Flow, Resample, Scale, Select, Ticker, get_flow
from har_datasets.viz.style import BLUES, INK

flow = get_flow("multiscale")
print(flow.description)
by_hand = Flow(
    steps=[Select(modalities=["acc", "gyro"]), Resample(fs=50)],
    window=Ticker(every=1.0, scales=[1, 5, Scale(size=20, fs=10)]),
)
print("same steps and ticker:", by_hand.steps == flow.steps and by_hand.window == flow.window)
print(flow.window.model_dump_json())

# %%
ds = hd.load("uci_har")
w = flow(ds)
print(w)
pd.DataFrame([
    {
        "scale": name,
        "role": "X (labels)" if name == w.scale else "view",
        "shape": (w.X if name == w.scale else w.views[name].X).shape,
        "fs (Hz)": w.fs if name == w.scale else w.views[name].fs,
        "offset (s)": 0.0 if name == w.scale else round(w.views[name].offset, 2),
    }
    for name in w.scales
]).set_index("scale")

# %% [markdown]
# `offset` is where each scale's window starts relative to `w.start` (the start of the 1 s window): the 5 s
# window starts 4 s earlier and the 20 s window about 19 s earlier, so all three end together at the tick. The
# first ticks of every session are dropped until 20 s of history exist (`Ticker(pad=True)` keeps them by
# repeating the first sample instead).
#
# ## One tick, three windows
#
# Take the tick 31 s into the first session. The subject stood until about 25 s, sat down (`stand_to_sit`)
# and has been sitting since about 28 s. The 1 s window only sees sitting; the 5 s window still contains the end
# of the transition; the 20 s window also remembers the standing before it. The figure combines
# `viz.plot_signals` and `viz.plot_labels` with one bar per window.

# %%
tick = 31.0
in_session = np.flatnonzero(w.sessions == 0)
row = int(in_session[np.argmin(np.abs(w.start[in_session] + 1.0 - tick))])  # the row whose 1 s window ends at the tick
sizes = {"1s": 1.0, "5s": 5.0, "20s": 20.0}
starts = {name: w.start[row] + (0.0 if name == w.scale else w.views[name].offset) for name in w.scales}
print(f"row {row}: label {str(w.y[row])!r}, subject {w.subjects[row]}, 1 s window starts at {w.start[row]:.2f} s")

acc = ["waist.acc.x", "waist.acc.y", "waist.acc.z"]
t0, duration = 5.0, 31.0
ramp = {"1s": BLUES[9], "5s": BLUES[5], "20s": BLUES[1]}  # one hue: darker = shorter window
fig, (top, bars, strip) = plt.subplots(
    3, 1, figsize=(10, 5.2), sharex=True, height_ratios=[3, 1.4, 0.7], layout="constrained"
)
viz.plot_signals(ds, 0, channels=acc, start=t0, duration=duration, ax=top)
viz.plot_labels(ds, 0, start=t0, duration=duration, ax=strip)
top.set_xlabel("")
for k, name in enumerate(w.scales):
    bars.barh(k, sizes[name], left=starts[name], height=0.6, color=ramp[name])
for ax in (top, bars):
    ax.axvline(tick, color=INK, lw=1)
bars.set_yticks(range(len(w.scales)), [f"{n} window" for n in w.scales])
bars.invert_yaxis()
viz.style_axes(bars, grid=None)
plt.show()

# %% [markdown]
# `viz.plot_window` draws every scale of one row on a shared time axis, at each scale's own sampling rate
# (the 20 s window has 200 samples at 10 Hz). The label window (the last second) is shaded on each.

# %%
viz.plot_window(w, row, channels=acc)
plt.show()

# %% [markdown]
# `w.view(name)` turns any scale into plain single-scale windows with the same rows, labels and subjects, so
# anything that accepts windows accepts each scale:

# %%
for name in w.scales:
    print(f"{name:>4}: {w.view(name)}")

# %% [markdown]
# ## Rows overlap
#
# Consecutive rows are one tick apart, so their windows overlap heavily: each new row adds one second of new
# data to every scale. Here are six consecutive ticks.

# %%
rows = np.arange(row, row + 6)
fig, ax = plt.subplots(figsize=(10, 3.4), layout="constrained")
for k, r in enumerate(rows):
    for name in reversed(w.scales):  # longest first, so the short windows are drawn on top
        start = w.start[r] + (0.0 if name == w.scale else w.views[name].offset)
        ax.barh(k, sizes[name], left=start, height=0.7, color=ramp[name], label=f"{name} window" if k == 0 else None)
    ax.plot(w.start[r] + 1.0, k, marker="|", color=INK, markersize=14)
ax.set_yticks(range(len(rows)), [f"row {r}" for r in rows])
ax.invert_yaxis()
ax.set_xlabel("time in session (s)")
ax.set_title("Six consecutive ticks (black mark: the tick); each row ends one second after the previous", loc="left")
handles, labels = ax.get_legend_handles_labels()
ax.legend(handles[::-1], labels[::-1], loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
viz.style_axes(ax, grid="x")
plt.show()

# %% [markdown]
# ## Ticker options
#
# * `anchor="end"` (default, causal), `"center"` or `"start"`: where the windows sit relative to the tick.
# * `label="mode"` (most common label in the label window) or `"anchor"` (the label at the tick itself).
# * `label_scale="5s"`: label rows by another scale's window; that scale then becomes `X`.
# * `pad=True`: keep the early ticks of a session by repeating its first samples; `min_purity` as for `Window`.
#
# `hd.make_multiscale_windows` is the same thing as a plain function. Here is how `anchor` moves the longer
# windows relative to the 1 s window (one subject's accelerometer only, to keep it quick):

# %%
one = Select(modalities=["acc"])(ds.filter(subjects=["1"]))
pd.DataFrame({
    anchor: {
        name: round(view.offset, 2)
        for name, view in hd.make_multiscale_windows(one, every=1.0, scales=[1, 5, 20], anchor=anchor).views.items()
    }
    for anchor in ["end", "center", "start"]
}).rename_axis("offset (s) of").T

# %% [markdown]
# ## Features per scale
#
# `compute_features` works on multi-scale windows too: it computes the features of every scale separately and
# puts them side by side, prefixing each column with its scale. Pass a mapping to use different features (or
# none) per scale.

# %%
from har_datasets.features import compute_features

F, names = compute_features(w, "statistical")
print(F.shape)
print([n for n in names if n.endswith("waist.acc.x__std")])

F2, names2 = compute_features(w, {"1s": "statistical", "20s": "spectral"})
print(F2.shape, names2[0], "...", names2[-1])

# %% [markdown]
# ## Does slow context help?
#
# Evaluate the same model with `statistical` features of the 1 s window only, of the 1 s and 5 s windows, and of
# all three. The rows, labels and folds are identical in the three runs (`hd.Folds` fixes the test subjects of
# each fold), so only the context differs. With a `Cache`, each scale's features are computed once and reused
# by the runs that need them.

# %%
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

cache = hd.Cache(persist="none", memory_items=8)  # in memory only
folds = hd.Folds.make(ds, "kfold-5")
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
configs = {
    "1 s": {"1s": "statistical"},
    "1 s + 5 s": {"1s": "statistical", "5s": "statistical"},
    "1 s + 5 s + 20 s": {"1s": "statistical", "5s": "statistical", "20s": "statistical"},
}
results = {
    name: hd.fit_evaluate(w, model=model, features=spec, strategy=folds, cache=cache) for name, spec in configs.items()
}

per_fold = pd.DataFrame({name: r.folds["f1_macro"].to_numpy() for name, r in results.items()}).rename_axis("fold")
per_fold.round(3)

# %%
fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained")
viz.plot_comparison(results, metric="f1_macro", ax=left)
viz.plot_class_delta(
    results["1 s"], results["1 s + 5 s + 20 s"], metric="f1", labels=("1 s", "1 s + 5 s + 20 s"), ax=right
)
plt.show()

# %%
pd.DataFrame({name: r.per_class()["f1"].astype(float) for name, r in results.items()}).round(3)

# %% [markdown]
# Slower context raises macro F1 from about 0.68 to 0.84, and every fold improves. The postural transitions gain
# the most: one second of a transition looks much the same whichever way the person is moving, while the 5 s
# and 20 s windows show where it started (lying, sitting or standing). Walking and the stairs gain too, from
# seeing several steps at once. Lying does not change: gravity gives it away within a second.
#
# Things to try next: different features per scale (`{"1s": "hand_crafted", "20s": "statistical"}`), labelling
# by a longer scale (`label_scale`), centred windows for offline analysis (`anchor="center"`, which looks into
# the future and so is not causal), or the `multiscale` preset on another dataset.
