from __future__ import annotations

import json

import numpy as np
import pytest
from pydantic import BaseModel

from har_datasets.evaluation import EvaluationReport, compute_report
from har_datasets.evaluation.report import SCHEMA_VERSION, FoldReport, Stats, compact_json

#: labels and subjects that look like JSON or Python syntax must come back unchanged
ODD = ["walk [ fast ]", "array([ 1., -1.])", 'say "hi", twice', "naïve café", "{}", "a\nb"]


def _report(classes=ODD, n_folds=2):
    rng = np.random.default_rng(0)
    folds = []
    for k in range(n_folds):
        t = rng.choice(classes, 30)
        p = np.where(rng.random(30) < 0.6, t, rng.choice(classes, 30))
        proba = rng.dirichlet(np.ones(len(classes)), size=30)
        folds.append(FoldReport(
            fold=k, train_subjects=["[s, 1]"], test_subjects=[f'"s{k}"'], n_train=60, n_test=30, fit_seconds=0.5,
            predict_seconds=0.1, best_params={"C": [1.0, 2.0], "name": "x [ y ]"},
            report=compute_report(t, p, proba, classes),
        ))  # fmt: skip
    return EvaluationReport.from_folds("kfold-2", list(classes), folds, folds[0].report, all_classes=[*classes, "z"])


def test_round_trip_keeps_odd_strings(tmp_path):
    rep = _report()
    text = rep.to_json()
    assert EvaluationReport.model_validate_json(text) == rep
    assert EvaluationReport.load(rep.save(tmp_path / "r.json")) == rep
    loaded = json.loads(text)
    assert loaded["classes"] == ODD and loaded["folds"][0]["train_subjects"] == ["[s, 1]"]
    assert "naïve café" in text  # not escaped
    assert rep.all_classes == [*ODD, "z"] and rep.schema_version == SCHEMA_VERSION


def test_compact_json_puts_flat_lists_on_one_line():
    class Table(BaseModel):
        rows: list[list[int]]
        names: list[str]
        nested: dict[str, list[float]]

    text = compact_json(Table(rows=[[1, 2], [3, 4]], names=["a [ b ]", "c"], nested={"x": [0.5]}))
    assert '"names": ["a [ b ]", "c"]' in text and "[1, 2]" in text and '"x": [0.5]' in text
    assert Table.model_validate_json(text) == Table(rows=[[1, 2], [3, 4]], names=["a [ b ]", "c"], nested={"x": [0.5]})
    assert compact_json(Table(rows=[], names=[], nested={})).count("[]") == 2


def test_stats_of_fewer_than_two_values_has_no_spread():
    assert Stats.of([0.5]).std is None and Stats.of([0.5]).mean == 0.5
    assert Stats.of([0.5, None]).std is None and Stats.of([0.5, None]).n == 1
    assert Stats.of([None]).n == 0 and Stats.of([]).mean is None
    assert Stats.of([1.0, 2.0, 4.0]).std == pytest.approx(np.std([1.0, 2.0, 4.0], ddof=1))
    single = _report(n_folds=1)
    assert single.across_folds["accuracy"].std is None and single.across_folds["accuracy"].n == 1


def test_older_reports_load_and_newer_ones_are_refused(tmp_path):
    rep = _report()
    old = json.loads(rep.model_dump_json())
    old["schema_version"] = 2
    old.pop("all_classes")
    back = EvaluationReport.model_validate(old)
    assert back.schema_version == 2 and back.all_classes is None  # numbers keep the conventions they had
    assert back.pooled == rep.pooled
    newer = {**json.loads(rep.model_dump_json()), "schema_version": SCHEMA_VERSION + 1}
    path = tmp_path / "newer.json"
    path.write_text(json.dumps(newer))
    with pytest.raises(ValueError, match="newer har-datasets"):
        EvaluationReport.load(path)
    with pytest.raises(ValueError, match="schema"):
        EvaluationReport.model_validate({**newer, "schema_version": "three"})
