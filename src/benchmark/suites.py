"""Predefined benchmark suites."""

from __future__ import annotations

from benchmark.config import Suite
from har_datasets.flows import Filter, Flow, get_flow
from har_datasets.models.baselines import RF, feature_model

STANDARD_FLOW = get_flow("standard")

FAMILIES = ["statistical", "temporal", "norms", "peaks", "spectral", "filterbank", "cepstral", "wavelet",
            "autoregressive", "complexity", "ecdf", "hand_crafted", "comprehensive"]  # fmt: skip

ALL_DATASETS = ["uci_har", "pamap2", "usc_had", "mhealth", "dsads", "wisdm19", "harth", "har70plus", "realdisp"]

SUITES: dict[str, Suite] = {
    "basic": Suite(
        name="basic",
        datasets=["uci_har", "usc_had", "pamap2"],
        models=["rf_hand_crafted", "hgb_hand_crafted", "logreg_hand_crafted", "rf_comprehensive", "fcn", "resnet"],
        strategies=["kfold-5"],
        flow=STANDARD_FLOW,
    ),
    "smoke": Suite(name="smoke", datasets=["usc_had"], models=["rf_statistical"], strategies=["kfold-3"]),
    "standard": Suite(
        name="standard",
        datasets=ALL_DATASETS,
        models=["rf_hand_crafted", "logreg_ecdf", "fcn"],
        strategies=["loso"],
        flow=STANDARD_FLOW,
        dataset_flows={
            "realdisp": Flow(
                steps=[Filter(where={"scenario": "ideal"}), *STANDARD_FLOW.steps], window=STANDARD_FLOW.window
            )
        },
    ),
    "features": Suite(
        name="features",
        datasets=["uci_har", "pamap2", "usc_had"],
        # one feature family at a time, each with the same random forest
        models=[feature_model(family, RF, f"rf_{family}") for family in FAMILIES],
        strategies=["kfold-5"],
        flow=STANDARD_FLOW,
    ),
}
