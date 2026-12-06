# %% [markdown]
# # 08 · Comparing methods: is the difference real?
#
# Notebooks 04 to 07 compare methods by their mean score over folds. A difference of 0.01 in macro F1 might be a
# real improvement, or it might be luck: which subjects happened to be in which fold, or a single subject that
# one method gets badly wrong. `hd.compare` answers that with standard statistical tests, for three situations:
#
# 1. **several models on one dataset**;
# 2. **one model in different settings** (flows, sensors, features) on one dataset;
# 3. **several models on several datasets**.
#
# The key idea is **pairing**. Every method is tested on the same subjects, so the right comparison is *per
# subject*: does method A beat method B for this person? Each subject is then a *block* of a repeated-measures
# design. Per-subject differences are much less noisy than per-method averages, because they cancel out how easy
# or hard each subject is. With several datasets, the block is a dataset instead, and methods are compared by
# their ranks within each dataset (Demšar, 2006).

# %%
import warnings

warnings.filterwarnings("ignore")  # keep the tutorial output readable (set before importing the libraries)

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import har_datasets as hd
from har_datasets import viz
from har_datasets.flows import AddMagnitude, Flow, Resample, Select, Window

pd.set_option("display.precision", 3)
plt.rcParams["figure.dpi"] = 100
cache = hd.Cache()

# %% [markdown]
# ## Windows, folds and models
#
# The flows are the benchmark's patterns (`har_datasets.benchmark.FLOWS`): accelerometer only, accelerometer
# magnitude, and accelerometer plus gyroscope, all at 50 Hz in 2.56 s windows. The benchmark has already run them,
# so windows and hand-crafted features come straight from the cache.
#
# Folds are made **once per dataset**, from the dataset rather than from a particular flow. Every method and
# every flow of a dataset is then tested on exactly the same subjects, which is what makes the comparisons paired.

# %%
STEP_WINDOW = Window(size=2.56, step=1.28)
FLOWS = {
    "acc_magnitude": Flow(
        steps=[
            Select(modalities=["acc", "acc_body"]),
            Resample(fs=50),
            AddMagnitude(modalities=["acc", "acc_body"]),
            Select(axes=["norm"]),
        ],
        window=STEP_WINDOW,
    ),
    "acc_only": Flow(steps=[Select(modalities=["acc", "acc_body"]), Resample(fs=50)], window=STEP_WINDOW),
    "acc_gyro": Flow(steps=[Select(modalities=["acc", "acc_body", "gyro"]), Resample(fs=50)], window=STEP_WINDOW),
}


def scaled(model):
    return make_pipeline(StandardScaler(), model)


MODELS = {
    "logistic": scaled(LogisticRegression(max_iter=1000)),
    "LDA": LinearDiscriminantAnalysis(),
    "random forest": RandomForestClassifier(n_estimators=100, min_samples_leaf=2, n_jobs=-1, random_state=0),
    "k-NN": scaled(KNeighborsClassifier(n_neighbors=15)),
    "naive Bayes": scaled(GaussianNB()),
}

ds = hd.load("uci_har")
folds = hd.Folds.make(ds, "kfold-5")
windows = FLOWS["acc_gyro"](ds, cache=cache)
windows, [len(t) for t in folds.test]

# %% [markdown]
# ## 1 · Several models on one dataset
#
# Five classifiers on the same hand-crafted features of `uci_har` (30 subjects), on the same five folds.

# %%
results = {
    name: hd.fit_evaluate(windows, model, features="hand_crafted", strategy=folds, cache=cache)
    for name, model in MODELS.items()
}
pd.DataFrame({name: r.summary()["mean"] for name, r in results.items()}).loc[["f1_macro", "accuracy"]].T

# %% [markdown]
# Means over five folds hide how consistent each difference is. `hd.compare` recomputes the score of every
# **subject** from the saved out-of-fold predictions (so it works with k-fold, not only leave-one-subject-out),
# then tests the differences:

# %%
c = hd.compare(results, "f1_macro")
c

# %%
c.summary_frame()

# %% [markdown]
# **Friedman's test** asks whether the methods differ at all: it ranks the methods within each subject and checks
# whether some methods are consistently ranked better. Iman and Davenport's F version of it is less conservative.
# Kendall's W measures how much the subjects agree on the ranking, from 0 (no agreement) to 1 (every subject
# ranks the methods the same).

# %%
c.omnibus

# %% [markdown]
# Then every pair. Each row holds:
#
# * the mean per-subject difference, with a bootstrap confidence interval;
# * the Wilcoxon signed-rank test, which needs no normality assumption;
# * its effect size, the matched-pairs rank-biserial correlation (from -1 to 1: the balance of subjects where
#   `a` wins against those where it loses, weighted by how much);
# * wins, ties and losses over subjects;
# * the p-value adjusted for testing ten pairs at once (Holm).

# %%
cols = ["a", "b", "mean_difference", "ci_low", "ci_high", "effect_size", "wins", "losses", "p_value", "p_adjusted",
        "significant"]  # fmt: skip
c.table()[cols]

# %%
fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), layout="constrained", width_ratios=[1, 1.2])
viz.plot_paired(c, ax=axes[0])
viz.plot_differences(c, ax=axes[1])
plt.show()

# %% [markdown]
# On the left, one line per subject. Where the lines run parallel, the difference is consistent; where they
# cross, the better method depends on the subject. On the right, every pair's mean difference with its 95 %
# confidence interval: blue where the first method is significantly better, red where it is significantly
# worse.
#
# The **critical-difference diagram** summarises the ranking. Methods sit at their mean rank (1 is best), and a
# thick bar joins methods with no significant difference between any two of them. The bar above the axis is the
# Nemenyi critical difference: two mean ranks further apart than this differ significantly by the Nemenyi test.

# %%
viz.plot_critical_difference(c)
plt.show()

# %% [markdown]
# ### Folds as blocks, and the corrected t-test
#
# Scores per fold are also available (`unit="fold"`), but five folds are five blocks, which is little to test
# on. Folds also share most of their training subjects, so their scores are correlated and an ordinary paired
# t-test is overconfident. Nadeau and Bengio's corrected resampled t-test inflates the variance to account for that
# (`test="corrected_ttest"`):

# %%
by_fold = hd.compare(results, unit="fold", test="corrected_ttest", reference="random forest")
by_fold.table()[["a", "b", "n", "mean_difference", "p_value", "p_adjusted", "significant"]]

# %% [markdown]
# ## 2 · One model in different settings
#
# The same question applies to one model under different flows: does the gyroscope help, and does the
# orientation-invariant magnitude cost accuracy? The folds were made from the dataset, so all three flows are
# tested on the same subjects. With a baseline to compare against, `reference=` tests every setting against it
# only. That means fewer tests, so the correction costs less power.

# %%
settings = {
    name: hd.fit_evaluate(flow(ds, cache=cache), MODELS["logistic"], features="hand_crafted", strategy=folds,
                          cache=cache)
    for name, flow in FLOWS.items()
}  # fmt: skip
flows_c = hd.compare(settings, reference="acc_only")
flows_c.table()[cols]

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 4.2), layout="constrained")
viz.plot_paired(flows_c, ax=axes[0])
viz.plot_differences(flows_c, ax=axes[1])
plt.show()

# %% [markdown]
# Pairing is checked, not assumed. Comparing results that were tested on different subjects raises an error:

# %%
try:
    fewer = windows[windows.subjects != "1"]
    fewer_result = hd.fit_evaluate(fewer, MODELS["logistic"], features="hand_crafted")
    hd.compare({"all": results["logistic"], "fewer": fewer_result})
except ValueError as e:
    print(e)

# %% [markdown]
# ## 3 · Several models on several datasets
#
# Across datasets, scores are not comparable (macro F1 on `daphnet_fog` and on `mhealth` measure different
# things), but **ranks** are: on each dataset, which model came first, second, and so on? Demšar (2006)
# recommends exactly this. Friedman's test runs on the ranks over datasets, followed by pairwise tests and a
# critical-difference diagram. Each dataset contributes one score per model: its mean macro F1 over folds.
#
# Ten datasets, accelerometer only (every dataset has one), the same models:

# %%
DATASETS = ["daphnet_fog", "dsads", "gotov", "hang_time_har", "har70plus", "hhar", "mex", "mhealth", "uci_har",
            "usc_had"]  # fmt: skip
by_dataset = {}
for name in DATASETS:
    w = FLOWS["acc_only"](hd.load(name), cache=cache)
    by_dataset[name] = {
        m: hd.fit_evaluate(w, model, features="hand_crafted", strategy="kfold-5", cache=cache)
        for m, model in MODELS.items()
    }
many = hd.compare(by_dataset, "f1_macro")
many

# %%
many.wide().style.format("{:.3f}").highlight_max(axis=1, props="font-weight: bold")

# %%
viz.plot_critical_difference(many)
plt.show()
many.table()[cols]

# %% [markdown]
# Ten datasets are still few blocks: the critical difference is large, and only clearly separated models
# differ significantly. Demšar's advice applies: report the ranks and the diagram, and treat non-significant
# differences as "not shown to differ", not as "equal".
#
# Per-subject blocks across datasets (`unit="subject"`) give many more blocks, but they weight large datasets
# more and mix very different populations. The per-dataset design answers the question usually asked: *which
# method works best across datasets?*

# %% [markdown]
# ## 4 · Cross-checking with Pingouin
#
# `c.frame()` is the long `dataset, method, block, score` table that statistics packages expect, so any of them
# can take over. [Pingouin](https://pingouin-stats.org) is not a dependency of `har_datasets` (it is GPL-3.0, this
# package is MIT); it is installed with the `notebooks` dependency group. Its Friedman test and Holm-adjusted
# Wilcoxon tests give the same numbers as above:

# %%
import pingouin as pg

df = c.frame()
friedman = pg.friedman(data=df, dv="score", within="method", subject="block")
pairs = pg.pairwise_tests(data=df, dv="score", within="method", subject="block", parametric=False, padjust="holm")
print(f"Friedman: pingouin Q={friedman['Q'].iloc[0]:.3f} p={friedman['p_unc'].iloc[0]:.3g}; "
      f"har_datasets chi2={c.omnibus.statistic:.3f} p={c.omnibus.p_value:.3g}")  # fmt: skip
ours = c.table().set_index(["a", "b"])["p_adjusted"]
pairs.assign(har_datasets=[ours.get((a, b), ours.get((b, a))) for a, b in zip(pairs["A"], pairs["B"], strict=True)])[
    ["A", "B", "W_val", "p_unc", "p_corr", "har_datasets"]
]

# %% [markdown]
# Pingouin offers much more on the same table: repeated-measures ANOVA, Bayes factors, sphericity tests and
# effect sizes of many kinds.
#
# ## Saving
#
# A `Comparison` is typed and saves as JSON, like an evaluation report: the scores of every block, the tests and
# their settings, so it can be reloaded, re-plotted and checked later.

# %%
path = c.save(hd.results_dir("examples", "08_uci_har_models.json"))
again = hd.evaluation.Comparison.load(path)
again == c, path.name

# %% [markdown]
# ## Summary
#
# * Compare methods **per subject** on one dataset (paired, from the saved predictions), and **by rank per
#   dataset** across datasets.
# * Make folds once per dataset and reuse them, so every comparison is paired; `compare` checks that it is.
# * Report the effect (mean difference and its confidence interval, wins and losses), not only the p-value, and
#   correct for testing many pairs.
# * Next: notebook 09 pools many datasets to learn representations from all of them.
