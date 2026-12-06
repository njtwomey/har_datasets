from __future__ import annotations

import json

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import har_datasets as hd
from har_datasets.evaluation import EvaluationReport
from har_datasets.flows import Flow, Window


def test_reports_record_provenance(dataset, tmp_path):
    w = Flow(window=Window(size=2.0, step=1.0))(dataset)
    assert w.recipe is not None and json.loads(w.recipe)["source"] == "synthetic"
    r = hd.fit_evaluate(
        w,
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        features="statistical",
        strategy="kfold-2",
    )
    p = r.report.provenance
    assert p is not None and p.dataset == "synthetic" and p.windows == w.fingerprint
    assert p.recipe["flow"]["window"]["size"] == 2.0
    assert p.features["preset"] == "statistical"
    assert "LogisticRegression" in json.dumps(p.model)
    assert {"python", "numpy", "scikit-learn"} <= set(p.versions) and p.created
    assert r.report.schema_version == 3 and r.report.all_classes == list(w.classes)
    # windows saved and loaded keep their recipe
    back = hd.Windows.load(w.save(tmp_path / "w.npz"))
    assert back.recipe == w.recipe


def test_version_1_reports_still_load(windows, tmp_path):
    r = hd.fit_evaluate(
        windows,
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        features="statistical",
        strategy="kfold-2",
    )
    old = json.loads(r.report.model_dump_json())
    old["schema_version"] = 1
    old.pop("provenance")
    for part in [old["pooled"], *(f["report"] for f in old["folds"])]:
        part.pop("segments")
    path = tmp_path / "old.json"
    path.write_text(json.dumps(old))
    back = EvaluationReport.load(path)
    assert back.provenance is None and back.pooled.segments is None
    assert back.pooled.flat()["accuracy"] == r.report.pooled.overall.accuracy
