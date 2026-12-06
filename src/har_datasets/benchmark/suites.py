"""Predefined suites, and the flows and models they are made of."""

from __future__ import annotations

from har_datasets.benchmark.config import Suite
from har_datasets.datasets.registry import list_datasets
from har_datasets.flows import AddMagnitude, Filter, Flow, Resample, Select, Window, get_flow
from har_datasets.models import Component
from har_datasets.models.baselines import RF, feature_model

STANDARD_FLOW = get_flow("standard")

#: the accelerometer: ``acc``, or ``acc_body`` where a dataset only has body acceleration (``ku_har``)
_ACC = ["acc", "acc_body"]
_WINDOW = Window(size=2.56, step=1.28)

#: named flows for suites that compare preprocessing (``har bench run --flows``); other names are looked up in
#: :data:`har_datasets.flows.FLOWS`
FLOWS: dict[str, Flow] = {
    "acc_only": Flow(
        description="Accelerometer only (acc / acc_body) at 50 Hz, 2.56 s windows (50% overlap).",
        steps=[Select(modalities=_ACC), Resample(fs=50)],
        window=_WINDOW,
    ),
    "acc_magnitude": Flow(
        description="Orientation-invariant accelerometer vector magnitude at 50 Hz, 2.56 s windows (50% overlap).",
        steps=[Select(modalities=_ACC), Resample(fs=50), AddMagnitude(modalities=_ACC), Select(axes=["norm"])],
        window=_WINDOW,
    ),
    "acc_gyro": Flow(
        description="Accelerometer + gyroscope (where available) at 50 Hz, 2.56 s windows (50% overlap).",
        steps=[Select(modalities=[*_ACC, "gyro"]), Resample(fs=50)],
        window=_WINDOW,
    ),
    "all_imu": Flow(
        description="All IMU channels (acc, gyro, mag where available) at 50 Hz, 2.56 s windows (50% overlap).",
        steps=[Select(modalities=[*_ACC, "gyro", "mag"]), Resample(fs=50)],
        window=_WINDOW,
    ),
    "all_sensors": Flow(
        description="All sensor channels at 50 Hz, 2.56 s windows (50% overlap).",
        steps=[Resample(fs=50)],
        window=_WINDOW,
    ),
    "free_living": Flow(
        description="Accelerometer only at 30 Hz, 10 s non-overlapping windows (free-living convention).",
        steps=[Select(modalities=_ACC), Resample(fs=30)],
        window=Window(size=10.0, step=10.0),
    ),
}


def benchmark_flow(name: str) -> Flow:
    """A flow of :data:`FLOWS`, else a named flow of :data:`har_datasets.flows.FLOWS`.

    Raises:
        KeyError: If neither has the name.
    """
    if name in FLOWS:
        return FLOWS[name]
    try:
        return get_flow(name)
    except KeyError:
        raise KeyError(f"Unknown flow {name!r}; benchmark flows: {sorted(FLOWS)}, or a named flow") from None


def _scaled(name: str, target: str, **params: object) -> Component:
    """``StandardScaler`` then a linear classifier, as a component labelled ``name``."""
    return Component.of(
        "sklearn.pipeline.Pipeline",
        steps=[["scale", Component.of("sklearn.preprocessing.StandardScaler")], [name, Component.of(target, **params)]],
    ).named(name)


_LR, _SGD = "sklearn.linear_model.LogisticRegression", "sklearn.linear_model.SGDClassifier"

#: fast linear models for features computed by the suite (scaled inside each training fold); ``har bench run
#: --models`` also takes these names, next to those of :data:`har_datasets.models.BASELINES`
MODELS: dict[str, Component] = {
    "logreg": _scaled("logreg", _LR, C=1.0, max_iter=1000),
    "logreg_balanced": _scaled("logreg_balanced", _LR, C=1.0, max_iter=1000, class_weight="balanced"),
    "sgd": _scaled("sgd", _SGD, loss="log_loss", alpha=1e-4, max_iter=1000, tol=1e-3),
    "sgd_hinge": _scaled("sgd_hinge", _SGD, loss="hinge", alpha=1e-4, max_iter=1000, tol=1e-3),
}

FAMILIES = ["statistical", "temporal", "norms", "peaks", "spectral", "filterbank", "cepstral", "wavelet",
            "autoregressive", "complexity", "ecdf", "hand_crafted", "comprehensive"]  # fmt: skip

ALL_DATASETS = ["uci_har", "pamap2", "usc_had", "mhealth", "dsads", "wisdm19", "harth", "har70plus", "realdisp"]

#: REALDISP's sessions with the sensors placed by the researchers (the usual benchmark convention)
_IDEAL_REALDISP = Filter(where={"scenario": "ideal"})

SUITES: dict[str, Suite] = {
    "smoke": Suite(
        name="smoke",
        description="One small dataset and one quick model: checks the pipeline end to end.",
        datasets=["usc_had"],
        models=["rf_statistical"],
        strategies=["kfold-3"],
    ),
    "basic": Suite(
        name="basic",
        description="Feature-based and deep baselines on three datasets.",
        datasets=["uci_har", "usc_had", "pamap2"],
        models=["rf_hand_crafted", "hgb_hand_crafted", "logreg_hand_crafted", "rf_comprehensive", "fcn", "resnet"],
        strategies=["kfold-5"],
        flow=STANDARD_FLOW,
    ),
    "standard": Suite(
        name="standard",
        description="A forest, a linear model and a deep model, leave-one-subject-out on nine datasets.",
        datasets=ALL_DATASETS,
        models=["rf_hand_crafted", "logreg_ecdf", "fcn"],
        strategies=["loso"],
        flow=STANDARD_FLOW,
        dataset_flows={"realdisp": Flow(steps=[_IDEAL_REALDISP, *STANDARD_FLOW.steps], window=STANDARD_FLOW.window)},
    ),
    "features": Suite(
        name="features",
        description="One feature family at a time, each with the same random forest.",
        datasets=["uci_har", "pamap2", "usc_had"],
        models=[feature_model(family, RF, f"rf_{family}") for family in FAMILIES],
        strategies=["kfold-5"],
        flow=STANDARD_FLOW,
    ),
    "linear": Suite(
        name="linear",
        description=(
            "Linear models on hand-crafted features, for every dataset and three sensor patterns (add --only-prepared "
            "to skip datasets not downloaded yet). kfold-5 runs as loso on datasets with fewer than 5 subjects."
        ),
        datasets=list_datasets(),
        flows={name: FLOWS[name] for name in ("acc_only", "acc_magnitude", "acc_gyro")},
        models=[MODELS["logreg"], MODELS["sgd"]],
        features="hand_crafted",
        strategies=["kfold-5"],
        dataset_steps={"realdisp": [_IDEAL_REALDISP]},
    ),
}


def get_suite(name: str) -> Suite:
    """A suite of :data:`SUITES`.

    Raises:
        KeyError: If the name is unknown.
    """
    try:
        return SUITES[name]
    except KeyError:
        raise KeyError(f"Unknown suite {name!r}; available: {sorted(SUITES)}") from None
