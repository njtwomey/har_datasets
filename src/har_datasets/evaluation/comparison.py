"""Statistical comparison of evaluations: is one method better than another, or was it luck?

One function, :func:`compare`, answers three questions:

* **One model in different settings** (flows, sensors, features) or **several models on one dataset**: every
  method was tested on the same subjects, so scores are *paired* by subject (or by fold), and each subject is
  a block of a repeated-measures design::

      hd.compare({"logistic": a, "forest": b, "two-stage CRF": c})

* **Several models on several datasets**: one score per dataset and method (the mean over folds), compared by
  their ranks within each dataset (Demšar, 2006)::

      hd.compare({"pamap2": {"logistic": a1, "forest": b1}, "mhealth": {"logistic": a2, "forest": b2}})

What it reports (a typed :class:`Comparison`, saved as JSON like evaluation reports):

* per method: mean, sd and median score, and the mean rank over blocks;
* with three or more methods, Friedman's test (with Iman and Davenport's F, and Kendall's W); left out, with a
  warning, when every block ranks all methods equally (the test is undefined then);
* for every pair (or every method against a ``reference``): the mean difference with a bootstrap confidence
  interval, the Wilcoxon signed-rank test (or a paired t-test), its effect size (matched-pairs rank-biserial
  correlation, or Cohen's d_z), wins / ties / losses, and Holm-corrected p-values;
* the Nemenyi critical difference of mean ranks, for critical-difference diagrams
  (:func:`har_datasets.viz.plot_critical_difference`).

Pairing is checked: methods compared on one dataset must have been tested on the same subjects (or folds).
Evaluate them on the same :class:`~har_datasets.evaluation.splits.Folds` to guarantee it.

The scores are a long table (:func:`scores`, :meth:`Comparison.frame`) with ``dataset, method, block, score``
columns, the layout statistics packages expect. With Pingouin, for example::

    df = comparison.frame()
    pg.friedman(data=df, dv="score", within="method", subject="block")
    pg.pairwise_tests(data=df, dv="score", within="method", subject="block", parametric=False, padjust="holm")

References:
    J. Demšar. Statistical comparisons of classifiers over multiple data sets. JMLR 7, 2006.
    C. Nadeau and Y. Bengio. Inference for the generalization error. Machine Learning 52, 2003.
"""

from __future__ import annotations

import itertools
import math
import re
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict
from scipy import stats

from har_datasets.evaluation.metrics import compute_report
from har_datasets.evaluation.report import EvaluationReport, compact_json
from har_datasets.evaluation.result import Evaluation, finite, probability_matrix
from har_datasets.evaluation.timeline import frame_segments
from har_datasets.logging import logger

type Result = Evaluation | EvaluationReport
type Results = Mapping[str, Result] | Mapping[str, Mapping[str, Result]]
type Unit = Literal["subject", "fold", "dataset"]
type Test = Literal["wilcoxon", "ttest", "corrected_ttest"]

#: metrics where lower is better (ranks and wins are flipped for them)
LOWER_IS_BETTER = frozenset({
    "error_rate", "log_loss", "brier", "ece", "mce", "overconfidence", "over_segmentation", "switches_per_minute",
    "events_fragmented", "events_merged", "events_deleted", "events_inserted",
})  # fmt: skip
_PROBABILISTIC = re.compile(
    r"log_loss|brier|top_\d_accuracy|auroc_.*|average_precision_.*|ece|mce|mean_confidence|overconfidence"
)
_SEGMENT = frozenset({
    "segment_edit", "segment_f1_10", "segment_f1_25", "segment_f1_50", "over_segmentation", "switches_per_minute",
    "events_fragmented", "events_merged", "events_deleted", "events_inserted",
})  # fmt: skip


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Score(_Model):
    """One score: a method on one block (a subject, a fold or a dataset) of one dataset."""

    dataset: str
    method: str
    block: str
    score: float


class MethodSummary(_Model):
    """One method's scores over the blocks."""

    method: str
    n: int
    mean: float
    std: float
    median: float
    mean_rank: float


class Omnibus(_Model):
    """Friedman's test that all methods perform alike (three or more methods that do not tie in every block)."""

    test: str
    statistic: float
    p_value: float
    df: float
    #: Iman and Davenport's less conservative F version (Demšar recommends it)
    iman_davenport_f: float | None
    iman_davenport_p: float | None
    #: Kendall's coefficient of concordance: 0 (no agreement between blocks on the ranking) to 1
    kendall_w: float


class Pairwise(_Model):
    """Method ``a`` against method ``b`` over the same blocks (differences are ``a - b``)."""

    a: str
    b: str
    n: int
    mean_a: float
    mean_b: float
    mean_difference: float
    ci_low: float
    ci_high: float
    test: str
    statistic: float
    p_value: float
    p_adjusted: float
    effect_size: float | None
    effect_size_name: str
    #: blocks where a beats b, ties with it, loses to it
    wins: int
    ties: int
    losses: int
    significant: bool


class Comparison(_Model):
    """The outcome of :func:`compare`."""

    metric: str
    unit: str
    higher_is_better: bool
    test: str
    correction: str
    alpha: float
    confidence: float
    methods: list[str]
    datasets: list[str]
    n_blocks: int
    summary: list[MethodSummary]
    omnibus: Omnibus | None
    pairwise: list[Pairwise]
    #: Nemenyi critical difference of mean ranks at ``alpha``
    critical_difference: float | None
    scores: list[Score]

    def __repr__(self) -> str:
        best = min(self.summary, key=lambda s: s.mean_rank)
        omni = f", friedman p={self.omnibus.p_value:.3g}" if self.omnibus else ""
        n_sig = sum(p.significant for p in self.pairwise)
        return (
            f"Comparison({self.metric} by {self.unit}, methods={len(self.methods)}, blocks={self.n_blocks}{omni}, "
            f"best={best.method!r}, significant pairs={n_sig}/{len(self.pairwise)})"
        )

    def frame(self) -> pd.DataFrame:
        """The scores as a long table: ``dataset, method, block, score``."""
        return pd.DataFrame([s.model_dump() for s in self.scores])

    def wide(self) -> pd.DataFrame:
        """The scores as a table: one row per block, one column per method."""
        df = self.frame()
        df["block"] = (
            df["dataset"] + "/" + df["block"] if len(self.datasets) > 1 and self.unit != "dataset" else df["block"]
        )
        return df.pivot(index="block", columns="method", values="score")[self.methods]

    def table(self) -> pd.DataFrame:
        """The pairwise comparisons, one row per pair."""
        return pd.DataFrame([p.model_dump() for p in self.pairwise])

    def ranks(self) -> pd.Series:
        """Mean rank of every method (1 is best), best first."""
        return pd.Series({s.method: s.mean_rank for s in self.summary}, name="mean_rank").sort_values()

    def summary_frame(self) -> pd.DataFrame:
        """Per-method summary, best mean rank first."""
        return pd.DataFrame([s.model_dump() for s in self.summary]).set_index("method").sort_values("mean_rank")

    def to_json(self) -> str:
        """Indented JSON with innermost arrays on one line."""
        return compact_json(self)

    def save(self, path: str | Path) -> Path:
        """Write :meth:`to_json` to ``path``."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json())
        return path

    @classmethod
    def load(cls, path: str | Path) -> Comparison:
        """Read a comparison written by :meth:`save`."""
        return cls.model_validate_json(Path(path).read_text())


# ---------------------------------------------------------------------------------------------- scores


def _report(result: Result) -> EvaluationReport:
    return result.report if isinstance(result, Evaluation) else result


def _nested(results: Results) -> dict[str, dict[str, Result]]:
    """``{dataset: {method: result}}`` (a single dataset is named after the results' provenance)."""
    values = list(results.values())
    if not values:
        raise ValueError("Nothing to compare")
    nested: dict[str, dict[str, Result]] = {}
    flat: dict[str, Result] = {}
    for key, value in results.items():
        if isinstance(value, Mapping):
            nested[str(key)] = dict(value)
        else:
            flat[str(key)] = value
    if nested and flat:
        raise ValueError("Give either {method: result} or {dataset: {method: result}}, not a mix")
    if nested:
        return nested
    names = {p.dataset for r in flat.values() if (p := _report(r).provenance) is not None}
    if len(names) > 1:
        raise ValueError(
            f"These results come from different datasets {sorted(names)}: compare them as "
            "{dataset: {method: result}}"
        )
    return {names.pop() if names else "dataset": flat}


def _subject_scores(result: Result, metric: str) -> dict[str, float | None]:
    if not isinstance(result, Evaluation):
        raise TypeError("Per-subject scores need the predictions: pass Evaluation objects (or unit='fold')")
    df = result.predictions
    classes = list(result.classes)
    use_proba = bool(_PROBABILISTIC.fullmatch(metric))
    out: dict[str, float | None] = {}
    for subject, part in df.groupby("subject", sort=True):
        if metric in _SEGMENT:
            seg = frame_segments(part)
            out[str(subject)] = None if seg is None else seg.flat().get(metric)
            continue
        proba = finite(probability_matrix(part, classes)) if use_proba else None  # a model's NaN: no score
        flat = compute_report(part["y_true"], part["y_pred"], proba, classes).flat()
        if metric not in flat:
            raise KeyError(f"Unknown metric {metric!r}; available: {sorted(flat)}")
        out[str(subject)] = flat[metric]
    return out


def _fold_scores(result: Result, metric: str) -> dict[str, float | None]:
    report = _report(result)
    out = {}
    for f in report.folds:
        flat = f.report.flat()
        if metric not in flat:
            raise KeyError(f"Unknown metric {metric!r}; available: {sorted(flat)}")
        out[f"fold{f.fold}"] = flat[metric]
    return out


def _dataset_score(result: Result, metric: str) -> float | None:
    s = _report(result).across_folds.get(metric)
    if s is None:
        raise KeyError(f"Unknown metric {metric!r}; available: {sorted(_report(result).across_folds)}")
    return s.mean


def _check_pairing(dataset: str, methods: Mapping[str, Result], unit: Unit) -> None:
    """Raise unless every method was tested on the same subjects (and, per fold, the same folds)."""
    reports = {m: _report(r) for m, r in methods.items()}
    if unit == "fold":
        folds = {m: [(f.fold, sorted(f.test_subjects)) for f in r.folds] for m, r in reports.items()}
        first, ref = next(iter(folds.items()))
        for m, f in folds.items():
            if f != ref:
                raise ValueError(
                    f"{dataset}: {m!r} and {first!r} used different folds; per-fold scores are only paired on the "
                    "same folds (evaluate with the same hd.Folds, or compare by subject)"
                )
    subjects = {m: sorted({s for f in r.folds for s in f.test_subjects}) for m, r in reports.items()}
    first, ref_s = next(iter(subjects.items()))
    for m, s in subjects.items():
        if s != ref_s:
            missing = sorted(set(ref_s) ^ set(s))
            raise ValueError(
                f"{dataset}: {m!r} and {first!r} were tested on different subjects (differ in {missing[:10]}); "
                "evaluate every method on the same windows and folds"
            )


def scores(results: Results, metric: str = "f1_macro", unit: Unit | None = None) -> pd.DataFrame:
    """Scores as a long table, one row per (dataset, method, block): the input of :func:`compare`.

    Args:
        results: ``{method: result}`` (one dataset) or ``{dataset: {method: result}}``. Results are
            :class:`~har_datasets.evaluation.runner.Evaluation` objects (or, except per subject, their reports).
        metric: Any overall or segment metric name (``f1_macro``, ``accuracy``, ``ece``, ``segment_f1_50``, ...).
        unit: The block: ``"subject"`` (default for one dataset; computed from the predictions, so it works for
            k-fold too), ``"fold"``, or ``"dataset"`` (default for several: the mean over folds).

    Returns:
        A frame with columns ``dataset, method, block, score``. Blocks without a score for every method (an
        undefined metric) are dropped.

    Raises:
        ValueError: If methods of one dataset were not tested on the same subjects or folds, or a dataset lacks a
            method the others have.
    """
    nested = _nested(results)
    if unit is None:
        unit = "dataset" if len(nested) > 1 else "subject"
    methods = list(next(iter(nested.values())))
    for dataset, by_method in nested.items():
        if sorted(by_method) != sorted(methods):
            raise ValueError(f"{dataset} has methods {sorted(by_method)}, others have {sorted(methods)}")
    rows = []
    for dataset, by_method in nested.items():
        if unit != "dataset":
            _check_pairing(dataset, by_method, unit)
        for method in methods:
            result = by_method[method]
            if unit == "dataset":
                values: dict[str, float | None] = {dataset: _dataset_score(result, metric)}
            elif unit == "fold":
                values = _fold_scores(result, metric)
            else:
                values = _subject_scores(result, metric)
            rows += [{"dataset": dataset, "method": method, "block": b, "score": v} for b, v in values.items()]
    df = pd.DataFrame(rows, columns=["dataset", "method", "block", "score"])
    undefined = df[df["score"].isna()][["dataset", "block"]].drop_duplicates()
    if len(undefined):
        logger.warning("{} block(s) without a {} for every method are left out", len(undefined), metric)
        keep = ~df.set_index(["dataset", "block"]).index.isin(undefined.set_index(["dataset", "block"]).index)
        df = df[keep]
    return df.astype({"score": float}).reset_index(drop=True)


# ---------------------------------------------------------------------------------------------- tests


def _holm(p: Sequence[float]) -> list[float]:
    """Holm's step-down adjusted p-values."""
    p_arr = np.asarray(p, dtype=np.float64)
    m = len(p_arr)
    order = np.argsort(p_arr)
    adjusted = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p_arr[order]))
    out = np.empty(m)
    out[order] = adjusted
    return out.tolist()


def _adjust(p: Sequence[float], correction: str) -> list[float]:
    if correction == "holm":
        return _holm(p)
    if correction == "bonferroni":
        return [min(1.0, x * len(p)) for x in p]
    return list(p)


def _paired_test(d: np.ndarray, test: Test, correction_factor: float | None) -> tuple[float, float, float | None, str]:
    """Statistic, p-value and effect size of the paired differences ``d``."""
    if test == "wilcoxon":
        nz = d[d != 0]
        if len(nz) == 0:
            return 0.0, 1.0, 0.0, "rank_biserial"
        ranks = stats.rankdata(np.abs(nz))
        w_plus, w_minus = float(ranks[nz > 0].sum()), float(ranks[nz < 0].sum())
        res = stats.wilcoxon(nz)
        return float(res.statistic), float(res.pvalue), (w_plus - w_minus) / (w_plus + w_minus), "rank_biserial"
    sd = float(d.std(ddof=1)) if len(d) > 1 else 0.0
    dz = float(d.mean() / sd) if sd > 0 else None
    if sd == 0:
        return 0.0, 1.0 if d.mean() == 0 else 0.0, dz, "cohen_dz"
    var = sd**2 * (1 / len(d) + (correction_factor or 0.0)) if test == "corrected_ttest" else sd**2 / len(d)
    t = float(d.mean() / np.sqrt(var))
    return t, float(2 * stats.t.sf(abs(t), df=len(d) - 1)), dz, "cohen_dz"


def _bootstrap_ci(d: np.ndarray, confidence: float, n_boot: int, seed: int) -> tuple[float, float]:
    if len(d) < 2:
        return float(d.mean()), float(d.mean())
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    lo, hi = np.quantile(means, [(1 - confidence) / 2, (1 + confidence) / 2])
    return float(lo), float(hi)


def _friedman(M: np.ndarray, ranks: np.ndarray) -> Omnibus | None:
    """Friedman's test on scores ``M`` (blocks x methods), or None if every block ranks all methods equal."""
    n, k = M.shape
    tied = bool((ranks == ranks[:, :1]).all())
    chi2, p = (math.nan, math.nan) if tied else (float(v) for v in stats.friedmanchisquare(*M.T))
    if not (math.isfinite(chi2) and math.isfinite(p)):
        warnings.warn(
            "Friedman's test is undefined here (every block ranks all methods equally, e.g. identical scores) and is "
            "left out: omnibus is None",
            UserWarning,
            stacklevel=3,
        )
        return None
    denom = n * (k - 1) - chi2
    f_id = (n - 1) * chi2 / denom if denom > 0 else None
    p_id = float(stats.f.sf(f_id, k - 1, (k - 1) * (n - 1))) if f_id is not None else None
    return Omnibus(
        test="friedman", statistic=chi2, p_value=float(p), df=float(k - 1), iman_davenport_f=f_id,
        iman_davenport_p=p_id, kendall_w=chi2 / (n * (k - 1)),
    )  # fmt: skip


def nemenyi_cd(k: int, n: int, alpha: float = 0.05) -> float:
    """Nemenyi critical difference of mean ranks for ``k`` methods over ``n`` blocks (Demšar, 2006)."""
    q = float(stats.studentized_range.ppf(1 - alpha, k, np.inf)) / math.sqrt(2)
    return q * math.sqrt(k * (k + 1) / (6 * n))


def compare(
    results: Results,
    metric: str = "f1_macro",
    *,
    unit: Unit | None = None,
    test: Test = "wilcoxon",
    reference: str | None = None,
    correction: Literal["holm", "bonferroni", "none"] = "holm",
    alpha: float = 0.05,
    confidence: float = 0.95,
    n_boot: int = 5000,
    seed: int = 0,
    higher_is_better: bool | None = None,
) -> Comparison:
    """Compare methods statistically (see the module docstring).

    Args:
        results: ``{method: result}`` for one dataset, or ``{dataset: {method: result}}`` for several, in the
            order to report them.
        metric: The metric to compare (any overall or segment metric).
        unit: What a block is: ``"subject"``, ``"fold"`` or ``"dataset"`` (see :func:`scores`).
        test: Paired test per pair: ``"wilcoxon"`` (signed-rank, the default: no normality assumption),
            ``"ttest"``, or ``"corrected_ttest"`` (Nadeau and Bengio's correction for overlapping training sets,
            for ``unit="fold"`` on one dataset).
        reference: Compare every method with this one only (more power than all pairs, when there is a baseline).
        correction: Multiple-comparison correction of the pairwise p-values.
        alpha: Significance level (also of the critical difference).
        confidence: Level of the bootstrap confidence intervals of mean differences.
        n_boot: Bootstrap resamples.
        seed: Bootstrap seed.
        higher_is_better: Direction of the metric (default: from its name, see :data:`LOWER_IS_BETTER`).

    Returns:
        The :class:`Comparison`.

    Raises:
        ValueError: Fewer than two methods or blocks, unpaired results, or an invalid option.
    """
    df = scores(results, metric, unit)
    nested = _nested(results)
    unit_ = unit or ("dataset" if len(nested) > 1 else "subject")
    methods = list(next(iter(nested.values())))
    if len(methods) < 2:
        raise ValueError("Need at least two methods to compare")
    if reference is not None and reference not in methods:
        raise ValueError(f"reference {reference!r} is not one of {methods}")
    if test == "corrected_ttest" and (unit_ != "fold" or len(nested) > 1):
        raise ValueError("corrected_ttest is for unit='fold' on a single dataset")
    higher = metric not in LOWER_IS_BETTER if higher_is_better is None else higher_is_better
    df = df.assign(key=df["dataset"] + "/" + df["block"])
    wide = df.pivot(index="key", columns="method", values="score")[methods]
    n = len(wide)
    if n < 2:
        raise ValueError(f"Need at least two blocks, got {n}")
    M = wide.to_numpy(dtype=np.float64)
    ranks = stats.rankdata(-M if higher else M, axis=1)
    mean_ranks = ranks.mean(0)
    summary = [
        MethodSummary(method=m, n=n, mean=float(M[:, j].mean()), std=float(M[:, j].std(ddof=1)),
                      median=float(np.median(M[:, j])), mean_rank=float(mean_ranks[j]))
        for j, m in enumerate(methods)
    ]  # fmt: skip
    k = len(methods)
    omnibus = _friedman(M, ranks) if k >= 3 else None
    factor = None
    if test == "corrected_ttest":
        folds = _report(next(iter(next(iter(nested.values())).values()))).folds
        factor = float(np.mean([f.n_test / f.n_train for f in folds]))
    pairs = (
        [(reference, m) for m in methods if m != reference]
        if reference is not None
        else list(itertools.combinations(methods, 2))
    )
    raw: list[dict[str, object]] = []
    p_values: list[float] = []
    for a, b in pairs:
        d = wide[a].to_numpy() - wide[b].to_numpy()
        statistic, p, effect, effect_name = _paired_test(d, test, factor)
        lo, hi = _bootstrap_ci(d, confidence, n_boot, seed)
        better = d > 0 if higher else d < 0
        p_values.append(p)
        raw.append({
            "a": a, "b": b, "n": n, "mean_a": float(wide[a].mean()), "mean_b": float(wide[b].mean()),
            "mean_difference": float(d.mean()), "ci_low": lo, "ci_high": hi, "test": test, "statistic": statistic,
            "p_value": p, "effect_size": effect, "effect_size_name": effect_name, "wins": int(better.sum()),
            "ties": int((d == 0).sum()), "losses": int((~better & (d != 0)).sum()),
        })  # fmt: skip
    adjusted = _adjust(p_values, correction)
    pairwise = [
        Pairwise.model_validate({**r, "p_adjusted": pa, "significant": pa < alpha})
        for r, pa in zip(raw, adjusted, strict=True)
    ]
    return Comparison(
        metric=metric, unit=unit_, higher_is_better=higher, test=test, correction=correction, alpha=alpha,
        confidence=confidence, methods=methods, datasets=list(nested), n_blocks=n, summary=summary, omnibus=omnibus,
        pairwise=pairwise, critical_difference=nemenyi_cd(k, n, alpha),
        scores=[Score.model_validate(r) for r in df.drop(columns="key").to_dict("records")],
    )  # fmt: skip
