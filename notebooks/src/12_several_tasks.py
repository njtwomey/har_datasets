# %% [markdown]
# # 12 · Several tasks per recording: Opportunity
#
# Most datasets give each sample one label, the activity. Opportunity (Roggen et al., 2010; Chavarriaga et al.,
# 2013) labels the same recordings on seven tracks at once. Four people wore 66 inertial channels (accelerometers,
# gyroscopes and magnetometers on the arms, back, hips, knees and feet) while they went through a morning routine
# in a kitchen. Each moment is labelled with:
#
# * the **locomotion** (lying, sitting, standing, walking), which is the activity here;
# * one of 17 **gestures** (open the fridge, close drawer 2, drink, ...);
# * one of five **high-level activities** (early morning, coffee time, sandwich time, cleanup, relaxing);
# * for each arm, the **action** (reach, open, cut, sip, ...) and the **object** (cup, knife, fridge, ...).
#
# In har_datasets the tracks besides the activity are **tasks**. They share the samples, channels and subjects, and
# any of them can become the **target**, the labels that windows, models and evaluations use. This notebook:
#
# 1. shows the tasks of a dataset and how much of the time each one labels;
# 2. draws one recording on several tracks;
# 3. switches the target, and merges a task's classes, with `ds.task`, `Task` and `Relabel(task=)`;
# 4. makes windows labelled for every task, and shows which windows each task keeps;
# 5. evaluates every task with one model and the same folds (`fit_evaluate_tasks`), paired by subject;
# 6. gives gestures a **null class**, so that a model can also say "no gesture";
# 7. fits a model per task and predicts a new recording on every track;
# 8. declares tasks for a dataset of your own.

# %%
import os
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")  # keep the tutorial output readable (set before importing the libraries)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier

import har_datasets as hd
from har_datasets import viz
from har_datasets.features import compute_features
from har_datasets.flows import Flow, Relabel, Task, Window
from har_datasets.viz.style import title

# The default data location (./.data_caches) is relative to the working directory: run from the repo root.
while not Path("pyproject.toml").exists() and Path.cwd() != Path.cwd().parent:
    os.chdir("..")

pd.set_option("display.precision", 3)
plt.rcParams["figure.dpi"] = 100

ds = hd.load("opportunity")
ds

# %% [markdown]
# ## 1 · The tasks of a dataset
#
# The repr already lists them: the target is the activity (4 classes) and there are six more tasks. `task_names`
# gives all seven, the target first:

# %%
ds.task_names

# %% [markdown]
# A dataset declares its tasks in its `DatasetInfo`, like its activities: each task maps the native labels of the
# files to classes, and `None` marks a sample as unlabelled for that task. The high-level track, for example:

# %%
ds.info.tasks["high_level"]

# %% [markdown]
# Each task labels a different part of the time. Locomotion labels 83% of it. A gesture is under way 29% of the
# time, and the left arm is busy 17% of it. Nearly every sample with a gesture or an arm action also has a
# locomotion label. A high-level activity, though, also covers time whose posture nobody labelled: 13% of the
# high-level time has no locomotion label.


# %%
def labelled(d: hd.HARDataset) -> np.ndarray:
    """Whether each sample (of all sessions, in order) has a label for the dataset's target."""
    return np.concatenate([s.labels for s in d.sessions]) >= 0


has_activity = labelled(ds)
rows = {}
for name in ds.task_names:
    has = labelled(ds.task(name))
    rows[name] = {
        "classes": len(ds.task(name).classes),
        "labelled (h)": has.sum() / ds.fs / 3600,
        "share of the time": has.mean(),
        "also has an activity": (has & has_activity).sum() / has.sum(),
    }
pd.DataFrame(rows).T

# %% [markdown]
# `ds.task(name)` is the same dataset with that task as the target, so everything that works on activities works
# on it, here the time per class:

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), layout="constrained", width_ratios=[1.5, 1])
viz.plot_class_durations(ds.task("gestures"), ax=axes[0])
viz.plot_class_durations(ds.task("high_level"), ax=axes[1])
title(axes[0], "opportunity: time per gesture")
title(axes[1], "opportunity: time per high-level activity")
plt.show()

# %% [markdown]
# ## 2 · One recording, several tracks
#
# Each person did five "activities of daily living" runs (ADL1 to ADL5), free within a loose script, and a
# "drill" run that repeats each gesture twenty times. Here are the first five minutes of the longest ADL session
# of S1. Each strip is one task (colours are per task; grey is unlabelled):

# %%
sessions = pd.DataFrame([{"subject": s.subject, **s.meta, "minutes": len(s) / ds.fs / 60} for s in ds.sessions])
adl = sessions[(sessions.subject == "S1") & sessions.run.str.startswith("ADL")]
i = int(adl.minutes.idxmax())
print(f"session {i}:", dict(sessions.loc[i]))

tracks = ["activity", "high_level", "gestures", "right_arm_action", "right_arm_object"]
fig, axes = plt.subplots(len(tracks), 1, figsize=(13, 4.2), sharex=True, layout="constrained")
for ax, name in zip(axes, tracks, strict=True):
    viz.plot_labels(ds.task(name), i, duration=300, ax=ax, legend=False)
    ax.set_ylabel(name.replace("_", " "), rotation=0, ha="right", va="center")
    ax.set_xlabel("")
axes[-1].set_xlabel("time (s)")
plt.show()

# %% [markdown]
# The tracks nest. A high-level activity lasts minutes, locomotion changes every few seconds to minutes, a gesture
# takes a second or two, and the right arm's actions change several times within one gesture: in this session
# the right arm changes action about 520 times, against 136 changes of gesture and 11 of high-level activity.
# What happens at the moment the gestures start:


# %%
def runs(d: hd.HARDataset, session: int, start: float, end: float) -> list[str]:
    """The labels of one session between two times, one entry per run of equal labels."""
    codes = d.sessions[session].labels[int(start * d.fs) : int(end * d.fs)]
    starts = np.r_[0, np.flatnonzero(np.diff(codes)) + 1]
    return [d.classes[c] if c >= 0 else "·" for c in codes[starts]]


first = np.flatnonzero(ds.task("gestures").sessions[i].labels >= 0)[0] / ds.fs
for name in tracks:
    print(f"{name:>17}:", " → ".join(runs(ds.task(name), i, first - 1, first + 12)))

# %% [markdown]
# ## 3 · Switching the target, merging classes
#
# `ds.task("gestures")` makes the gestures the target. The activity becomes one of the tasks, so nothing is lost,
# and `.task("activity")` switches back:

# %%
gestures = ds.task("gestures")
print(gestures)
print(gestures.task("activity"))

# %% [markdown]
# In a flow the same switch is the `Task` step, and `Relabel` merges a task's classes. With `task=`, `Relabel`
# maps that task's labels and leaves the target alone. Here the 17 gestures become five kinds (open, close,
# clean, drinking and toggle), with the activity still the target:

# %%
kinds = {g: g.split("_")[0] for g in ds.tasks["gestures"]}
merged = Relabel(task="gestures", mapping=kinds)(ds)
print(merged)
print("gestures:", merged.tasks["gestures"])

# the same with the gestures as the target, as a flow (steps are data: the flow saves as JSON)
flow = Flow(steps=[Task(name="gestures"), Relabel(mapping=kinds)], window=Window(size=2.0, step=1.0))
assert Flow.model_validate_json(flow.model_dump_json()) == flow
print(flow.model_dump_json()[:150], "...")
flow(ds)

# %% [markdown]
# ## 4 · Windows for every task
#
# A window gets a label for every task: the most common label among its samples for that task (and the share
# of its samples that have that label, its *purity*). By default, though, windowing keeps only the windows that
# are labelled for the **target**, the activity here. That loses the high-level windows whose posture is
# unlabelled. With `keep_unlabelled=True` every window is kept, and each task then chooses its own:

# %%
default = Flow(steps=[], window=Window(size=2.0, step=1.0))(ds)
w = Flow(steps=[], window=Window(size=2.0, step=1.0, keep_unlabelled=True))(ds)
print(w)
pd.DataFrame(
    {
        name: {
            "windows (default)": len(default.task(name)),
            "windows (keep_unlabelled)": len(w.task(name)),
            "mean purity": w.task(name).purity.mean(),
        }
        for name in w.task_names
    }
).T

# %% [markdown]
# `w.task(name)` keeps the windows labelled for `name`; `w.task(name, labelled=False)` keeps them all, with
# label `""` where the task has none. Gestures are short, so many 2 s windows overlap the start or end of one:
# their mean purity is 0.84, against 0.92 for locomotion and nearly 1 for the high-level activities. The arm actions,
# which change every second or so, are the least pure.

# %% [markdown]
# ## 5 · Every task, one model, the same folds
#
# `hd.fit_evaluate_tasks` evaluates one model on each task. Each task trains and tests its own copies on its own
# windows, but the folds are made once, from all the windows. Fold `k` holds out the same person for every task,
# so the results pair up by subject.
#
# The features do not depend on the labels, so they are computed once for all windows and handed over as a
# matrix (one row per window); each task takes the rows of its windows. Extremely randomised trees are fast on
# these 5,775 features and as accurate here as a random forest, though a random forest reaches a higher macro F1
# on the right arm's actions and objects (0.51 against 0.41 and 0.46).

# %%
cache = hd.Cache()
F, names = compute_features(w, "hand_crafted", cache)
print(F.shape)

model = ExtraTreesClassifier(n_estimators=100, min_samples_leaf=2, class_weight="balanced", n_jobs=-1, random_state=0)
tasks = ["activity", "high_level", "gestures", "right_arm_action", "right_arm_object"]
results = hd.fit_evaluate_tasks(w, model, tasks=tasks, features=F, strategy="loso")

summary = {}
for name, evaluation in results.items():
    y = w.task(name).y
    overall = evaluation.report.pooled.overall
    summary[name] = {
        "classes": len(evaluation.report.classes),
        "windows": len(y),
        "majority share": pd.Series(y).value_counts(normalize=True).iloc[0],
        "accuracy": overall.accuracy,
        "balanced accuracy": overall.balanced_accuracy,
        "macro F1": overall.f1.macro,
    }
pd.DataFrame(summary).T

# %% [markdown]
# Every evaluation records its task (`report.provenance.task`), and saves and loads like any other. Because
# the folds are shared, the same held-out person can be followed across the tasks:

# %%
per_subject = pd.DataFrame(
    {name: {f.test_subjects[0]: f.report.overall.f1.macro for f in e.report.folds} for name, e in results.items()}
)
per_subject

# %%
fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
viz.plot_subjects(results, "f1_macro", ax=ax)
plt.show()

# %% [markdown]
# S3 is the hardest person for four of the five tasks: part of what makes a subject hard is the person, whatever
# the task. A per-subject comparison like this needs the shared folds: with folds made per task, the held-out
# people could differ from task to task.
#
# The confusion matrix of the gestures shows what is hard about them. An "open" and a "close" of the same object
# are confused with each other (a fifth of the fridge closings are taken for openings), and so are the three
# drawers, which differ only in height. Drinking, opening door 2, cleaning the table, closing door 1 and opening
# the fridge are recognised best, each 85% of the time or more:

# %%
fig, ax = plt.subplots(figsize=(9, 8), layout="constrained")
viz.plot_confusion(results["gestures"], ax=ax)
plt.show()

# %% [markdown]
# ## 6 · A null class: "no gesture"
#
# The gesture model above was trained and tested only on windows **with** a gesture. Deployed, it would name a
# gesture for every window, though most of the time there is none. The Opportunity challenge therefore scores
# gestures with a **null class** for the time between them. `Relabel(task=..., unlabelled="null")` gives the
# samples without a gesture that class, so every window is labelled for the task:

# %%
null_flow = Flow(
    steps=[Relabel(task="gestures", unlabelled="null")], window=Window(size=2.0, step=1.0, keep_unlabelled=True)
)
with_null = null_flow(ds).task("gestures")
print(with_null)
print(f"null windows: {(with_null.y == 'null').mean():.0%}")

# %% [markdown]
# The windows are the same as `w`'s (only a label changed), so the feature matrix is reused as it is:

# %%
assert np.array_equal(with_null.start, w.start) and np.array_equal(with_null.subjects, w.subjects)
null_result = hd.fit_evaluate(with_null, model, features=F, strategy="loso")
pooled = null_result.report.pooled
gesture_classes = [c for c in null_result.report.classes if c != "null"]
pd.DataFrame(
    {
        "without null": {
            "macro F1": results["gestures"].report.pooled.overall.f1.macro,
            "mean recall of the gestures": np.mean(
                [results["gestures"].report.pooled.per_class[c].recall for c in gesture_classes]
            ),
        },
        "with null": {
            "macro F1": pooled.overall.f1.macro,
            "mean recall of the gestures": np.mean([pooled.per_class[c].recall for c in gesture_classes]),
        },
    }
)

# %% [markdown]
# With a null class the task is much harder. Seven windows in ten are null, and the trees, even with balanced
# class weights, call almost all of them null (its recall is about 0.99). Most gestures are then missed: the mean
# recall of the 17 gestures falls far below what it was when the model knew a gesture was under way. Spotting a
# two-second gesture in a continuous stream is the hard part of this dataset. Sequence models (notebook 07),
# shorter windows or a dedicated detection stage are the usual next steps.

# %% [markdown]
# ## 7 · A model per task, on a new recording
#
# For deployment, `hd.fit` trains on all the windows it is given. A model fitted on `w.task(name)` predicts that
# task: `Fitted.task` records which one, and `Fitted.evaluate` scores windows on that task, whatever their
# target. Here S4 plays the new person:

# %%
train, test = w[w.subjects != "S4"], w[w.subjects == "S4"]
fitted = {name: hd.fit(train.task(name), model, features="hand_crafted") for name in ["activity", "high_level"]}
fitted["high_level"]

# %%
on_s4 = {name: f.evaluate(test) for name, f in fitted.items()}
pd.DataFrame(
    {name: {"task": fitted[name].task, "macro F1": e.report.pooled.overall.f1.macro} for name, e in on_s4.items()}
).T

# %% [markdown]
# The timelines of the longest S4 session, true labels above and predictions below, for both tasks:

# %%
fig, axes = plt.subplots(2, 1, figsize=(13, 3.8), layout="constrained")
for ax, (name, evaluation) in zip(axes, on_s4.items(), strict=True):
    viz.plot_timeline(evaluation, subject="S4", ax=ax)
    title(ax, f"S4: {name.replace('_', ' ')}")
plt.show()

# %% [markdown]
# Locomotion is followed closely. The high-level predictions flicker from window to window, though each true
# activity lasts minutes: every window is judged on its own two seconds. Smoothing the predictions over time
# (notebook 07) suits this task.
#
# `Fitted.predict` labels any windows, labelled or not. With `labelled=False`, `test.task("high_level", ...)`
# keeps the S4 windows nobody gave a high-level activity, and the model names one for each of them as well:

# %%
predictions = fitted["high_level"].predict(test.task("high_level", labelled=False))
unlabelled = predictions[predictions.y_true == ""]
print(f"{len(unlabelled)} of {len(predictions)} S4 windows have no high-level label; predicted as:")
unlabelled.y_pred.value_counts()

# %% [markdown]
# ## 8 · Tasks in a dataset of your own
#
# A builder declares its tasks in `DatasetInfo.tasks` and yields their native labels next to the activity's,
# one per sample, in `RawSession(tasks=...)`. A toy wrist accelerometer with the room as a second task (`build`
# converts it in memory, without downloading or saving anything):

# %%
from har_datasets import DatasetBuilder, DatasetInfo, RawSession, imu

INFO = DatasetInfo(
    name="toy_rooms",
    title="A toy dataset with the room as a second task",
    authors="You",
    year=2026,
    homepage="https://example.org/toy_rooms",
    citation="@misc{toy_rooms}",
    fs=25.0,
    n_subjects=2,
    channels=tuple(imu("wrist_left", modalities=("acc",))),
    labels={"w": "walking", "s": "standing", "-": None},
    tasks={"room": {"k": "kitchen", "h": "hall", "-": None}},  # native label -> class; None: unlabelled
    files=(),
)


class ToyRooms(DatasetBuilder):
    """Normally `generate_sessions` parses the files that `download()` extracted under `root`."""

    info = INFO

    def generate_sessions(self, root: Path):
        rng = np.random.default_rng(0)
        n = 25 * 60  # one minute per person
        walking = (np.arange(n) // 250) % 2 == 0  # 10 s walking, 10 s standing, ...
        room = np.where(np.arange(n) < n // 2, "k", "h")  # the first half in the kitchen
        room[:25] = "-"  # nobody noted the room during the first second
        for subject in ("a", "b"):
            acc = np.c_[np.sin(np.arange(n) / 4) * walking, np.zeros(n), np.full(n, 9.81)]
            yield RawSession(
                subject=subject,
                data=acc + 0.1 * rng.standard_normal((n, 3)),
                labels=np.where(walking, "w", "s"),
                tasks={"room": room},
            )


toy = ToyRooms().build(root=Path.cwd())
print(toy)
toy.task("room").class_durations()

# %% [markdown]
# Registering the builder (`@hd.register`) makes it loadable by name, with the processed copy cached like the
# catalogue's (see `examples/custom_dataset.py`). From then on the tasks work as they did for Opportunity.
#
# ## Summary
#
# * A task is another label track over the same samples. `ds.task_names` lists them, `ds.task(name)` and the
#   `Task` step make one the target, and `Relabel(task=...)` maps one task's classes without touching the target.
# * Windows carry every task. Use `Window(keep_unlabelled=True)` when the tasks label different parts of the time,
#   and `w.task(name)` to take the windows of one.
# * `hd.fit_evaluate_tasks` evaluates each task on the same folds, so the results pair up by subject. Give it a
#   precomputed feature matrix to compute the features once for every task.
# * `Relabel(task=..., unlabelled="null")` adds a null class, which a deployed model needs to be able to say
#   "none of these".
# * `hd.fit` on `w.task(name)` gives a model of that task; `Fitted.task` records which.
#
# Notebook 11 uses a second task too, the room in the SPHERE challenge. The high-level activities last minutes,
# far longer than a window: notebook 05 (several time scales) and notebook 07 (sequence models) give a model
# more context.
