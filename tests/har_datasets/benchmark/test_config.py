from __future__ import annotations

from har_datasets.benchmark import Experiment, Suite
from har_datasets.benchmark.suites import SUITES
from har_datasets.flows import Filter, Flow, Resample, Window, get_flow


def test_suite_expands_grid():
    suite = Suite(name="s", datasets=["a", "b"], models=["m1", "m2"], strategies=["loso", "kfold-3"])
    exps = suite.experiments()
    assert len(exps) == 8
    assert len({e.id for e in exps}) == 8
    assert Experiment.model_validate_json(exps[0].model_dump_json()) == exps[0]


def test_id_leaves_out_execution_settings():
    one = Experiment(dataset="uci_har", n_jobs=1)
    assert Experiment(dataset="uci_har", n_jobs=8).id == one.id
    assert Experiment(dataset="uci_har", seed=1).id != one.id  # what is computed still counts
    suite = Suite(name="s", datasets=["a"], models=["m1", "m2"])
    parallel = suite.model_copy(update={"n_jobs": 4})
    assert [e.id for e in parallel.experiments()] == [e.id for e in suite.experiments()]


def test_ids_of_round_one_are_kept():
    """Results saved by the benchmark before it moved into the package keep their ids (so they are not rerun)."""
    assert Experiment(dataset="uci_har").id == "uci_har__rf_hand_crafted__loso__816c66dd"
    assert (
        Experiment(dataset="realdisp", model="logreg_ecdf", strategy="kfold-5", features="hand_crafted", seed=3).id
        == "realdisp__logreg_ecdf__kfold-5__3e12b5ac"
    )
    ids = {e.id for e in SUITES["standard"].experiments()}
    assert {"uci_har__rf_hand_crafted__loso__816c66dd", "realdisp__rf_hand_crafted__loso__a803566e"} <= ids
    assert [e.id for e in SUITES["smoke"].experiments()] == ["usc_had__rf_statistical__kfold-3__bb26f454"]


def test_named_flows_are_in_the_id_but_not_its_hash():
    flow = Flow(steps=[Resample(fs=25)], window=Window(size=2, step=1))
    plain = Experiment(dataset="a", flow=flow)
    named = Experiment(dataset="a", flow=flow, flow_name="slow rate")
    assert named.id == plain.id.replace("a__", "a__slow_rate__", 1)
    assert named.id.rsplit("__", 1)[1] == plain.id.rsplit("__", 1)[1]


def test_suite_with_several_flows_and_dataset_steps():
    fast, slow = (Flow(steps=[Resample(fs=fs)], window=Window(size=2, step=1)) for fs in (50, 25))
    ideal = Filter(where={"scenario": "ideal"})
    suite = Suite(name="s", datasets=["a", "realdisp"], models=["m"], flows={"fast": fast, "slow": slow},
                  features="statistical", dataset_steps={"realdisp": [ideal]})  # fmt: skip
    exps = suite.experiments()
    assert [(e.dataset, e.flow_name) for e in exps] == [("a", "fast"), ("a", "slow"), ("realdisp", "fast"),
                                                        ("realdisp", "slow")]  # fmt: skip
    assert exps[0].flow == fast and exps[2].flow.steps == [ideal, *fast.steps]
    assert all(e.features == "statistical" for e in exps)
    assert Suite.model_validate_json(suite.model_dump_json()) == suite


def test_dataset_flows_replace_the_flow():
    other = get_flow("acc_only")
    suite = Suite(name="s", datasets=["a", "b"], models=["m"], dataset_flows={"b": other})
    assert [e.flow for e in suite.experiments()] == [get_flow("standard"), other]
