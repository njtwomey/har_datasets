# %% [markdown]
# # 04 · Predictions: one call, everything measured
#
# This notebook trains simple scikit-learn classifiers on hand-crafted features and evaluates them the way HAR
# models should be evaluated: **by subject**, so the people in the test set were never seen in training.
#
# `hd.fit_evaluate` does the whole loop (features, folds, fitting, predicting) and then **measures everything, once**:
#
# * 49 overall metrics, for every fold, summarised across folds, and on all predictions pooled;
# * 14 metrics for every class, per fold and across folds;
# * confusion matrices (counts, and normalised by row and by column);
# * calibration (a reliability diagram, ECE, MCE, over-confidence);
# * the predictions as a **sequence** over time (segments, edit score, segmental F1, event errors);
# * scores **per subject**, recomputed from the saved predictions;
# * **provenance**: the data, the flow, the features, the model and the software versions.
#
# All of it goes into one typed report that saves as JSON next to every out-of-fold prediction, so no number has to
# be recomputed and nothing is lost. This notebook walks through what is in it.
# [04a](04a_ways_of_evaluating.ipynb) shows the different ways of evaluating with the same call: strategies,
# leakage, tuning and transfer between datasets.

# %%
import os
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")  # keep the tutorial output readable (set before importing the libraries)

import matplotlib.pyplot as plt
import pandas as pd

import har_datasets as hd
from har_datasets import viz  # plotting helpers (the `viz` extra: matplotlib)

# The default data location (./.data_caches) is relative to the working directory: run from the repo root.
while not Path("pyproject.toml").exists() and Path.cwd() != Path.cwd().parent:
    os.chdir("..")

pd.set_option("display.precision", 3)
pd.set_option("display.max_rows", 120)
plt.rcParams["figure.dpi"] = 100

# %%
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from har_datasets.flows import Relabel, get_flow

ds = hd.load("uci_har")
cache = hd.Cache(persist="none")  # in memory only: lets the runs below share windows and features
windows = get_flow("coarse")(ds, cache=cache)
print(windows)

# %% [markdown]
# ## Folds by subject
#
# `hd.Folds.make(ds, "kfold-5")` shuffles the 30 subjects (with a fixed seed) and splits them into five groups.
# Each fold tests on one group and trains on the other four. Making the folds once, from the dataset, and
# passing the same `Folds` to every experiment means every model and every flow below is tested on exactly the
# same people, fold by fold. `Folds` is plain data, so it can be saved next to the results.

# %%
folds = hd.Folds.make(ds, "kfold-5")
pd.DataFrame({"test subjects": [", ".join(t) for t in folds.test]}).rename_axis("fold")

# %% [markdown]
# ## Fit and evaluate
#
# `features="hand_crafted"` computes the 345 features once for all windows (extractors learn nothing from the
# data, so this cannot leak between folds). The model, a standardiser followed by logistic regression, is cloned
# and fitted separately in every fold.

# %%
logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
result = hd.fit_evaluate(windows, model=logreg, features="hand_crafted", strategy=folds, cache=cache)
result

# %% [markdown]
# ## Everything that was measured
#
# `result.summary()` lists every overall metric: its mean, standard deviation, minimum, maximum and median over the
# five folds, and its value on all out-of-fold predictions pooled together. Here is all of it, grouped by what each
# metric looks at:

# %%
SEQUENCE = ("segment_", "events_", "over_segmentation", "switches_per_minute")
PROBABILITY = ("log_loss", "brier", "top_", "auroc", "average_precision")
CALIBRATION = ("ece", "mce", "mean_confidence", "overconfidence")


def family(metric):
    """Which part of the predictions a metric looks at."""
    if metric.startswith("n_"):
        return "0 · counts"
    if metric.startswith(SEQUENCE):
        return "4 · sequence (segments over time)"
    if metric in CALIBRATION:
        return "3 · calibration"
    if metric.startswith(PROBABILITY):
        return "2 · probabilities"
    return "1 · labels"


summary = result.summary()
summary.index = pd.MultiIndex.from_tuples([(family(m), m) for m in summary.index], names=["family", "metric"])
print(f"{len(summary)} metrics, each with {summary.shape[1]} statistics")
summary.sort_index(level="family", sort_remaining=False)

# %% [markdown]
# * **Labels** (from the predicted labels alone). Precision, recall, F1, Jaccard and specificity come averaged three
#   ways: *macro* (every class counts the same), *micro* (every window counts the same) and *weighted* (by class
#   size). Cohen's kappa, Matthews' correlation (MCC) and adjusted balanced accuracy correct for chance (0 is
#   chance level); G-mean is the geometric mean of the per-class recalls, so one neglected class pulls it down.
# * **Probabilities** (when the model has `predict_proba`). Log loss and Brier score judge the probabilities
#   themselves; top-2 and top-3 accuracy count a window as right if the true class is among the two or three most
#   likely (and in part if it ties for the last place); AUROC and average precision measure how well the
#   probabilities rank windows, whatever the threshold.
# * **Calibration**: whether confidence matches accuracy (see below).
# * **Sequence**: windows come in time order, so predictions form segments that can be compared with the true
#   ones (see below).
#
# Macro and weighted averages follow scikit-learn: they are over the classes in the true or the predicted labels,
# and a class that is predicted but never true counts as zero where its value (its recall, say) is undefined. A
# class in neither, such as an activity a test subject never performed and was never predicted to, does not count.
# Undefined values themselves (recall of an absent class, AUROC with one class) are `None` in the report and NaN
# in tables.
#
# ## Per fold
#
# Every fold keeps its own complete report. `result.folds` has one row per fold: who was tested, how many windows,
# how long fitting and predicting took, tuned parameters (none here) and every metric:

# %%
result.folds

# %%
viz.plot_folds(result, metric="f1_macro")
plt.show()

# %% [markdown]
# ## Per subject
#
# A fold averages over the six people it tests. The predictions record each window's subject, so the score of every
# **person** can be recomputed from them, for any metric, whatever the strategy. `viz.plot_subjects` draws them
# from worst to best (`hd.evaluation.scores(..., unit="subject")` gives the numbers):

# %%
viz.plot_subjects(result)
plt.show()
per_subject = hd.evaluation.scores({"logistic regression": result}, "f1_macro", unit="subject")["score"]
fold_f1 = result.report.across_folds["f1_macro"]
print(f"standard deviation over folds: {fold_f1.std:.3f}, over subjects: {per_subject.std():.3f}")

# %% [markdown]
# The spread over folds understates how differently the model works for different people: one subject is far below
# the rest. Per-subject scores are also what `hd.compare` (below, and notebook 08) tests on.
#
# ## Where the mistakes are
#
# The confusion matrix counts, for each true activity (row), what the model predicted (column). Normalising
# each row turns the diagonal into per-class recall (in %). Most confusions are between sitting and standing,
# and between walking and going upstairs; transitions get mixed up with the postures they start or end in.

# %%
viz.plot_confusion(result, normalize="true")
plt.show()

# %% [markdown]
# The report keeps the counts and both normalisations (by row: recall; by column: precision), pooled and per fold:

# %%
result.confusion_matrix(normalize=None)

# %% [markdown]
# ## Per class
#
# Every class gets one-vs-rest metrics: the counts behind them (support, predicted, true and false positives and
# negatives), precision, recall, specificity, F1, Jaccard and, from the probabilities, AUROC, average precision and
# the Brier score:

# %%
result.per_class()

# %% [markdown]
# The same metrics per fold are summarised across folds. For the transitions, the hardest class:

# %%
pd.DataFrame({m: s.model_dump() for m, s in result.report.per_class_across_folds["transition"].items()}).T

# %%
viz.plot_per_class(result, metric="f1")
plt.show()

# %% [markdown]
# ## Are the probabilities trustworthy?
#
# A model is well calibrated when, among predictions made with 80% confidence, about 80% are right. The report
# stores a reliability diagram: predictions are binned by their confidence and each bin's accuracy is measured.
# Points below the diagonal mean over-confidence. The expected calibration error (ECE) is the average gap,
# weighted by how many predictions fall in each bin; the maximum calibration error (MCE) is the largest gap.

# %%
viz.plot_reliability(result)
plt.show()
calibration = result.report.pooled.calibration
overall = result.report.pooled.overall
print(f"ECE {calibration.ece:.3f}   MCE {calibration.mce:.3f}   mean confidence {overall.mean_confidence:.3f}   "
      f"accuracy {overall.accuracy:.3f}   over-confidence {overall.overconfidence:+.3f}")  # fmt: skip

# %% [markdown]
# ## The predictions over time
#
# Windows of a recording are in time order, so the predictions form **segments**: runs of one activity. Every report
# compares them with the true segments (notebook 07 is about models that improve these numbers):
#
# * over-segmentation: predicted segments per true segment, 1 when the model does not flicker;
# * the edit score: how similar the sequence of predicted activities is to the true one, ignoring their lengths;
# * segmental F1 at an intersection over union of 0.1, 0.25 and 0.5;
# * Ward et al.'s event errors: what became of every true event (found, fragmented into several, merged with a
#   neighbour, deleted) and what every predicted event is (correct, a fragment, a merge, or inserted from nothing).

# %%
segments = result.report.pooled.segments
pd.Series({
    "recordings": segments.n_chains, "minutes": segments.minutes,
    "true segments": segments.true_segments, "predicted segments": segments.predicted_segments,
    "over-segmentation": segments.over_segmentation,
    "switches per minute (true)": segments.switches_per_minute_true,
    "switches per minute (predicted)": segments.switches_per_minute_predicted,
    "edit score": segments.edit_score, "segmental F1 @ 0.10": segments.f1_at_10,
    "segmental F1 @ 0.25": segments.f1_at_25, "segmental F1 @ 0.50": segments.f1_at_50,
}).to_frame("pooled")  # fmt: skip

# %%
pd.concat({
    "true events": pd.Series(segments.true_events.model_dump()),
    "predicted events": pd.Series(segments.predicted_events.model_dump()),
}).to_frame("count")  # fmt: skip

# %% [markdown]
# The model predicts about 1.4 segments per true one: it flickers. Most true events are found intact, about one in
# nine is fragmented, and about a fifth of the predicted events overlap no true event of their class at all.
# `viz.plot_timeline` shows it for one recording:

# %%
viz.plot_timeline(result)
plt.show()

# %% [markdown]
# ## Where it came from
#
# The report records its **provenance**: the dataset and the fingerprint of the windows, the flow that made them,
# the features, the model with its parameters, the package versions and when it ran. A result file on its own says
# how to reproduce it.

# %%
provenance = result.report.provenance
pd.Series({
    "dataset": provenance.dataset,
    "windows": f"{provenance.n_windows} (fingerprint {provenance.windows})",
    "flow": " → ".join(step["kind"] for step in provenance.recipe["flow"]["steps"]),
    "window": provenance.recipe["flow"]["window"],
    "features": provenance.features["preset"],
    "model": " → ".join(step[1]["class"] for step in provenance.model["params"]["steps"]),
    "created": provenance.created,
    **{f"version of {k}": v for k, v in provenance.versions.items()},
}).to_frame("provenance")  # fmt: skip

# %% [markdown]
# ## Save and load
#
# `result.save(directory)` writes `results.json` (the full typed report) and `predictions.parquet` (every
# out-of-fold prediction with its class probabilities). `hd.results_dir("my_experiment")` gives a directory
# under `$HAR_DATA_HOME/results/`; here we point it at a throwaway location so the notebook leaves nothing
# behind. Save the folds too, so later experiments can reuse them.

# %%
import shutil
import tempfile

home = Path(tempfile.mkdtemp())
out = hd.results_dir("tutorials", "uci_har_logreg", home=home)
result.save(out)
folds.save(out / "folds.json")
print(out.relative_to(home), sorted(p.name for p in out.iterdir()))

loaded = hd.Evaluation.load(out)
same_folds = hd.Folds.load(out / "folds.json")
print("same report:", loaded.report == result.report, "  same folds:", same_folds == folds)
loaded.predictions.head()

# %% [markdown]
# Everything in the report is typed, so you look numbers up instead of recomputing them:

# %%
r = loaded.report
print("fold 2 test subjects:     ", r.folds[2].test_subjects)
print("fold 2 recall of walking: ", round(r.folds[2].report.per_class["walking"].recall, 3))
print("pooled micro precision:   ", round(r.pooled.overall.precision.micro, 4))
auroc = r.across_folds["auroc_macro"]
print(f"macro AUROC across folds:  mean {auroc.mean:.4f}, std {auroc.std:.4f}, range {auroc.min:.4f}-{auroc.max:.4f}")
print(r.to_json()[:400], "...")

# %% [markdown]
# ## The same metrics for any predictions
#
# Every number above is defined in one place, `hd.evaluation.compute_report`. It takes true labels, predicted
# labels and (optionally) probabilities from anywhere: a model trained in another framework, or predictions from a
# paper. Recomputing the pooled report from the saved predictions gives exactly the same numbers, and
# `frame_segments` does the same for the sequence metrics:

# %%
p = loaded.predictions
recomputed = hd.evaluation.compute_report(p["y_true"], p["y_pred"], loaded.probabilities, list(loaded.classes))
print("same overall metrics:", recomputed.overall == r.pooled.overall)
print("same per-class:      ", recomputed.per_class == r.pooled.per_class)
print("same segments:       ", hd.evaluation.frame_segments(p) == r.pooled.segments)
hd.evaluation.score(["walking", "sitting", "standing"], ["walking", "standing", "standing"])

# %% [markdown]
# ## A second model on the same features and folds
#
# The features are already in the cache, so only the random forest is fitted. Because the folds are the same, the
# two models can be compared on every metric, and `hd.compare` tests the difference **per subject** (notebook 08
# covers it in detail):

# %%
forest = RandomForestClassifier(n_estimators=150, n_jobs=4, random_state=0)
rf_result = hd.fit_evaluate(windows, model=forest, features="hand_crafted", strategy=folds, cache=cache)

both = pd.DataFrame({
    "logistic regression": result.summary()["mean"],
    "random forest": rf_result.summary()["mean"],
}).rename_axis("mean over folds")  # fmt: skip
both["difference"] = both["random forest"] - both["logistic regression"]
both.round(3)

# %%
hd.compare({"logistic regression": result, "random forest": rf_result}).table()[
    ["a", "b", "mean_difference", "ci_low", "ci_high", "wins", "ties", "losses", "p_value"]
]

# %%
viz.plot_comparison({"logistic regression": result, "random forest": rf_result}, metric="f1_macro")
plt.show()

# %% [markdown]
# The forest's macro F1 is a little lower on average, but per subject the difference is not significant: logistic
# regression is better for 14 of the 30 people and the forest for the other 16. The forest's probabilities, though,
# are much worse calibrated (ECE 0.076 against 0.029), something a table of accuracies alone would never show.
#
# ## Comparing two flows: accelerometer only vs accelerometer + gyroscope
#
# Does the gyroscope help? Make a second flow from the `acc_only` preset (adding the same coarse relabelling),
# evaluate the same model on the same folds, and compare. The per-fold table is a paired comparison: each row is
# the same test subjects.

# %%
acc_only = get_flow("acc_only")
acc_only = acc_only.model_copy(update={"steps": [*acc_only.steps, Relabel(mapping="coarse")]})
flows = {"acc only": acc_only, "acc + gyro": get_flow("coarse")}
results = {
    name: hd.fit_evaluate(flow(ds, cache=cache), model=logreg, features="hand_crafted", strategy=folds, cache=cache)
    for name, flow in flows.items()
}

per_fold = pd.DataFrame({name: res.folds["f1_macro"].to_numpy() for name, res in results.items()}).rename_axis("fold")
per_fold["difference"] = per_fold["acc + gyro"] - per_fold["acc only"]
per_fold

# %%
fig, (left, right) = plt.subplots(1, 2, figsize=(12, 3.4), layout="constrained")
viz.plot_comparison(results, metric="f1_macro", ax=left)
viz.plot_class_delta(
    results["acc only"], results["acc + gyro"], metric="f1", labels=("acc only", "acc + gyro"), ax=right
)
plt.show()

# %% [markdown]
# The gyroscope improves every fold. Per activity, it helps most with sitting vs standing and with the
# stairs, and makes little difference for lying (gravity alone gives that away) or the transitions.
#
# ## Keeping the fitted models
#
# By default the per-fold models are thrown away after predicting. With `hd.Cache(models=True)` each fitted
# model is stored on disk, keyed by the data, the features, the model's parameters and the training subjects.
# Running the identical evaluation again loads the models instead of refitting them, and
# `evaluation.model(fold, cache)` gives you a fold's fitted model back.

# %%
import time

model_cache = hd.Cache(directory=home / "cache", models=True)
start = time.perf_counter()
first = hd.fit_evaluate(windows, model=logreg, features="hand_crafted", strategy=folds, cache=model_cache)
fitted_in = time.perf_counter() - start
start = time.perf_counter()
again = hd.fit_evaluate(windows, model=logreg, features="hand_crafted", strategy=folds, cache=model_cache)
loaded_in = time.perf_counter() - start
print(f"first run: {fitted_in:.1f} s   second run (models loaded): {loaded_in:.1f} s")
print("identical predictions:", first.predictions["y_pred"].equals(again.predictions["y_pred"]))

fold0 = first.model(0, model_cache)
print(fold0)
shutil.rmtree(home)  # tidy up the throwaway results and cache

# %% [markdown]
# ## Summary
#
# One call to `fit_evaluate` gives:
#
# | what | where |
# | --- | --- |
# | 49 overall metrics: per fold, across folds and pooled | `summary()`, `folds`, `report.across_folds` |
# | 14 metrics per class, pooled, per fold and across folds | `per_class()`, `report.per_class_across_folds` |
# | confusion matrices: counts, by row, by column | `confusion_matrix()`, `viz.plot_confusion` |
# | calibration: reliability diagram, ECE, MCE, over-confidence | `report.pooled.calibration`, `viz.plot_reliability` |
# | segments and event errors over time | `report.pooled.segments`, `viz.plot_timeline` |
# | per-subject scores of any metric | `hd.evaluation.scores(..., unit="subject")` |
# | every out-of-fold prediction with probabilities | `predictions` (`predictions.parquet`) |
# | provenance: data, flow, features, model, versions | `report.provenance` |
# | paired statistical comparison | `hd.compare` (notebook 08) |
#
# **Next:** [04a_ways_of_evaluating](04a_ways_of_evaluating.ipynb) asks different questions with the same call:
# other strategies, a leaky split, tuning inside the folds and transfer to another dataset.
