from __future__ import annotations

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


def test_unknown_names_import_the_catalogue():
    """A fresh process that meets a dataset's modality (reading saved windows, say) finds it in the catalogue."""
    code = (
        "from har_datasets.core.info import ChannelSpec;"
        "print(ChannelSpec(placement='kitchen', modality='pir', axis='value', unit='1').kind)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "binary"
