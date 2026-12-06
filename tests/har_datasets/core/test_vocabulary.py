from __future__ import annotations

import json
import subprocess
import sys

import pytest

import har_datasets as hd
from har_datasets.core import vocabulary as voc


@pytest.fixture(autouse=True)
def _scratch_registry(monkeypatch):
    """Registrations made by a test are forgotten after it."""
    monkeypatch.setattr(voc, "_REGISTERED", dict(voc._REGISTERED))
    monkeypatch.setattr(voc, "_REGISTERED_SITES", dict(voc._REGISTERED_SITES))


def test_register_modality():
    with pytest.raises(ValueError, match="Unknown modality"):
        hd.ChannelSpec(placement="chest", modality="co2", axis="value", unit="ppm")
    co2 = hd.register_modality("co2", "ppm", description="carbon dioxide")
    assert co2 == voc.Modality("co2", "ppm", "scalar", "carbon dioxide")
    assert not co2.builtin and "co2" not in voc.MODALITIES  # the built-in vocabulary is unchanged
    assert hd.register_modality("co2", "ppm", description="carbon dioxide") == co2  # same again: nothing happens
    spec = hd.ChannelSpec(placement="chest", modality="co2", axis="value", unit="ppm")
    assert spec.kind == "scalar"
    assert voc.base_modality("co2_lp") == "co2"  # derived names work as for built-in modalities
    assert voc.get_modality("co2_lp") == co2
    assert list(voc.known_modalities())[-1] == "co2"


def test_register_modality_rejects():
    hd.register_modality("door", "1", kind="binary")
    with pytest.raises(ValueError, match="already registered"):
        hd.register_modality("door", "1", kind="scalar")
    with pytest.raises(ValueError, match="built-in"):
        hd.register_modality("acc", "g")
    with pytest.raises(ValueError, match="derived from 'acc'"):
        hd.register_modality("acc_ear", "m/s^2")
    with pytest.raises(ValueError, match="Invalid modality name"):
        hd.register_modality("Bad.Name", "1")
    with pytest.raises(ValueError, match="Invalid kind"):
        hd.register_modality("light", "lx", kind="colour")  # type: ignore[arg-type]
    with pytest.raises(KeyError, match="register_modality"):
        voc.get_modality("no_such_modality")


def test_builtin_kinds():
    assert voc.get_modality("acc").kind == "vector"
    assert voc.get_modality("acc_body_lp").kind == "vector"
    assert voc.get_modality("ecg").kind == "scalar"
    assert all(m.builtin for m in voc.known_modalities().values() if m.name in voc.MODALITIES)


def test_register_site():
    with pytest.raises(ValueError, match="Invalid placement"):
        hd.ChannelSpec(placement="garage", modality="acc", axis="x", unit="m/s^2")
    hd.register_site("garage", description="room: garage")
    c = hd.ChannelSpec(placement="garage", modality="acc", axis="x", unit="m/s^2")
    assert (c.site, c.side) == ("garage", None)
    with pytest.raises(ValueError, match="Invalid placement"):  # a site in the environment takes no side
        hd.ChannelSpec(placement="garage_left", modality="acc", axis="x", unit="m/s^2")
    hd.register_site("ear", on_body=True)  # a body site takes sides like the built-in ones
    assert voc.parse_placement("ear_left") == ("ear", "left")
    assert voc.known_sites()["ear"].on_body and not voc.known_sites()["wrist"].description
    assert hd.register_site("garage", description="room: garage").name == "garage"
    with pytest.raises(ValueError, match="already registered"):
        hd.register_site("garage", description="another garage")
    with pytest.raises(ValueError, match="already a valid placement"):
        hd.register_site("wrist_left")
    with pytest.raises(ValueError, match="Invalid site name"):
        hd.register_site("Garage")


def test_sphere_registers_without_changing_the_builtin_vocabulary():
    hd.get_info("sphere_challenge")
    for name in ("rssi", "pir", "video_in_view", "video_2d", "video_3d"):
        assert name in voc.known_modalities() and name not in voc.MODALITIES
    assert voc.get_modality("pir").kind == "binary"
    for site in ("kitchen", "living", "kitchen_ap"):
        assert site in voc.known_sites() and site not in voc.SITES


def test_unknown_names_import_the_catalogue(monkeypatch):
    """Files saved before datasets recorded their vocabulary: an unknown name imports the catalogue."""
    voc._REGISTERED.pop("pir", None)
    voc._REGISTERED_SITES.pop("kitchen", None)
    imported = []

    def fake_import(name: str) -> None:  # what importing the catalogue does: its modules register their names
        imported.append(name)
        voc._REGISTERED["pir"] = voc.Modality("pir", "1", "binary")
        voc._REGISTERED_SITES["kitchen"] = voc.Site("kitchen", on_body=False)

    monkeypatch.delitem(sys.modules, "har_datasets.datasets.catalogue")
    monkeypatch.setattr(voc.importlib, "import_module", fake_import)
    spec = hd.ChannelSpec(placement="kitchen", modality="pir", axis="value", unit="1")
    assert spec.kind == "binary" and imported == ["har_datasets.datasets.catalogue"]
    monkeypatch.setitem(sys.modules, "har_datasets.datasets.catalogue", object())  # imported: never again
    assert voc.base_modality("no_such_thing") is None and len(imported) == 1


def test_an_unknown_name_imports_the_catalogue_in_a_fresh_process():
    """Importing the vocabulary does not import the catalogue (the package loads lazily), so the fallback is real."""
    code = (
        "import json, sys; from har_datasets.core.vocabulary import get_modality; "
        "before = 'har_datasets.datasets.catalogue' in sys.modules; kind = get_modality('pir').kind; "
        "print(json.dumps([before, kind, 'har_datasets.datasets.catalogue' in sys.modules]))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert json.loads(out.stdout) == [False, "binary", True]


def test_names_with_a_trailing_newline_are_rejected():
    with pytest.raises(ValueError, match="Invalid site name"):
        hd.register_site("porch\n")
    with pytest.raises(ValueError, match="Invalid modality name"):
        hd.register_modality("door\n", "1")
    assert voc.base_modality("acc\n") is None
    with pytest.raises(ValueError, match="Unknown modality"):
        hd.ChannelSpec(placement="wrist", modality="acc\n", axis="x", unit="m/s^2")


def test_registrations_travel_with_the_data():
    hd.register_modality("co2", "ppm", description="carbon dioxide")
    hd.register_site("porch", description="outside")
    used = voc.used_vocabulary(["acc", "co2_lp", "co2"], ["wrist_left", "porch"])
    assert used == {
        "modalities": [{"name": "co2", "unit": "ppm", "kind": "scalar", "description": "carbon dioxide"}],
        "sites": [{"name": "porch", "on_body": False, "description": "outside"}],
    }
    assert voc.used_vocabulary(["acc"], ["wrist"]) == {}
    assert voc.vocabulary_key(["acc", "gyro"]) == ""
    assert voc.vocabulary_key(["co2_lp", "acc"]) == "co2:scalar"
    voc._REGISTERED.pop("co2")
    voc._REGISTERED_SITES.pop("porch")
    voc.register_vocabulary(used)
    assert voc.get_modality("co2").unit == "ppm" and voc.parse_placement("porch") == ("porch", None)
    voc.register_vocabulary(used)  # again: nothing happens
    voc.register_vocabulary(None)
    with pytest.raises(ValueError, match="registered as scalar"):
        voc.register_vocabulary({"modalities": [{"name": "co2", "unit": "ppm", "kind": "binary"}]})
    with pytest.raises(ValueError, match="on_body"):
        voc.register_vocabulary({"sites": [{"name": "porch", "on_body": True}]})


def test_a_fresh_process_reads_windows_with_custom_channels(tmp_path):
    """Saved windows register what they use, so a new session needs no registration of its own."""
    import numpy as np

    from har_datasets.core.windows import Windows

    hd.register_modality("co2", "ppm", kind="scalar")
    hd.register_site("porch")
    n = 4
    w = Windows(
        X=np.zeros((n, 1, 5), np.float32), y=np.array(["a"] * n), subjects=np.array(["1"] * n),
        sessions=np.zeros(n, np.int32), start=np.zeros(n), purity=np.ones(n), fs=10.0,
        channels=(hd.ChannelSpec(placement="porch", modality="co2", axis="value", unit="ppm"),), classes=("a",),
        dataset="d",
    )  # fmt: skip
    path = w.save(tmp_path / "w.npz")
    code = "import sys; from har_datasets.core.windows import Windows; print(Windows.load(sys.argv[1]).channel_names)"
    out = subprocess.run([sys.executable, "-c", code, str(path)], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "('porch.co2.value',)"
