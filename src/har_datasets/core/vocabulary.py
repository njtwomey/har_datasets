"""Controlled vocabularies shared by every dataset.

Everything a dataset exposes is expressed in these terms so that datasets can be compared and
combined:

* **Modalities** and their canonical SI units (derived names such as ``acc_lp`` extend them).
* **Placements**: ``<site>`` or ``<site>_<side>``, e.g. ``wrist_right``, ``chest``, ``thigh_dominant``.
* **Activities**: a flat set of fine-grained canonical labels, each assigned to one coarse group (see
  :mod:`har_datasets.core.activities`).

Custom modalities and sites
---------------------------

The built-in modalities and sites cover wearable sensors. A dataset with other sensors (signal strength at a
wireless access point, motion detectors in rooms, a person's position seen by a camera) declares them with
:func:`register_modality` and :func:`register_site`, without editing this module::

    from har_datasets.core.vocabulary import register_modality, register_site

    register_modality("pir", "1", kind="binary", description="passive infrared motion sensor: 1 while it fires")
    register_site("kitchen", description="a room of the house")
    ChannelSpec(placement="kitchen", modality="pir", axis="value", unit="1")  # kitchen.pir.value

Registered modalities work like built-in ones: ``Select(modalities=["pir"])`` picks them, steps can derive
``pir_<suffix>`` names from them, and ``ChannelSpec.kind`` reports their kind. Registration lasts for the process,
so register in the module that defines the dataset, at import time, as the SPHERE challenge module does
(:mod:`har_datasets.datasets.catalogue.sphere_challenge`); loading a dataset by name imports its module first.

Datasets and windows carry the registrations they use: saved ones record them (and loading registers them again), and
so do pickled ones, so worker processes (joblib, multiprocessing) and fresh sessions know them without registering
anything (see :func:`used_vocabulary` and :func:`register_vocabulary`). For files saved before that, a name that is
not known makes the vocabulary import the built-in catalogue (whose modules register what they use) before giving up.
"""

from __future__ import annotations

import importlib
import re
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal

# --------------------------------------------------------------------------------------------
# Modalities
# --------------------------------------------------------------------------------------------

#: What the channels of a modality are; transforms consult it:
#:
#: * ``"vector"``: components of a vector in the sensor's own frame (the x, y, z axes of acc, gyro, mag);
#: * ``"scalar"``: one continuous value per channel (ECG, heart rate, an angle, a signal strength, a coordinate);
#: * ``"binary"``: 0/1 states (a motion detector firing, a person in view). Value transforms (filters,
#:   normalisation, clipping) leave binary channels alone unless their modality is named, and resampling takes the
#:   nearest sample instead of interpolating, so they stay 0 or 1.
type ModalityKind = Literal["vector", "scalar", "binary"]

#: modality -> canonical unit, for the built-in modalities. Loaders convert raw values into these units where the
#: source documents its units; otherwise the channel's unit is recorded as "a.u.". Datasets add their own
#: modalities with :func:`register_modality`; they are not added here.
MODALITIES: dict[str, str] = {
    "acc": "m/s^2",  # accelerometer (includes gravity)
    "acc_body": "m/s^2",  # accelerometer with gravity removed (derived)
    "acc_grav": "m/s^2",  # gravity estimate (derived)
    "tilt": "rad",  # pitch / roll relative to gravity (derived)
    "gyro": "rad/s",
    "mag": "uT",
    "ecg": "mV",
    "hr": "bpm",
    "temp": "degC",
}
_BUILTIN_KINDS: dict[str, ModalityKind] = dict.fromkeys(("acc", "acc_body", "acc_grav", "gyro", "mag"), "vector")
_BUILTIN_DESCRIPTIONS: dict[str, str] = {
    "acc": "accelerometer, including gravity",
    "acc_body": "accelerometer with gravity removed",
    "acc_grav": "gravity estimated from an accelerometer",
    "tilt": "pitch and roll relative to gravity",
    "gyro": "gyroscope (angular velocity)",
    "mag": "magnetometer",
    "ecg": "electrocardiogram",
    "hr": "heart rate",
    "temp": "temperature",
}
#: a modality or site name: lower case letters, digits and underscores (no dots: they separate the parts of a
#: channel name); always matched with ``fullmatch``, so a trailing newline is not accepted
_NAME = re.compile(r"[a-z][a-z0-9_]*")


@dataclass(frozen=True)
class Modality:
    """A modality of the vocabulary.

    Attributes:
        name: The name used in channel names (``<placement>.<modality>.<axis>``).
        unit: Canonical unit of its channels.
        kind: What its channels are (see :data:`ModalityKind`).
        description: What it measures.
        builtin: Whether it is one of :data:`MODALITIES` (else it was added with :func:`register_modality`).
    """

    name: str
    unit: str
    kind: ModalityKind = "scalar"
    description: str = ""
    builtin: bool = False


_BUILTIN: dict[str, Modality] = {
    m: Modality(m, unit, _BUILTIN_KINDS.get(m, "scalar"), _BUILTIN_DESCRIPTIONS.get(m, ""), builtin=True)
    for m, unit in MODALITIES.items()
}
#: modalities added with :func:`register_modality`, in the order they were registered
_REGISTERED: dict[str, Modality] = {}


def _import_catalogue() -> bool:
    """Import the built-in dataset catalogue, whose modules register what they use. False if already imported."""
    name = "har_datasets.datasets.catalogue"
    if name in sys.modules:  # also while it is being imported: never recursively
        return False
    importlib.import_module(name)
    return True


def _resolve(modality: str) -> str | None:
    """The known modality ``modality`` is or derives from (longest known prefix), without importing anything."""
    if not _NAME.fullmatch(modality):
        return None
    name = modality
    while name not in _BUILTIN and name not in _REGISTERED:
        if "_" not in name:
            return None
        name = name.rsplit("_", 1)[0]
    return name


def base_modality(modality: str) -> str | None:
    """The vocabulary modality a name derives from, or None.

    A modality is valid if it is known (in :data:`MODALITIES` or added with :func:`register_modality`) or is one of
    them followed by ``_<suffix>``, as steps that name their output make (``Lowpass(..., into="acc_lp")``): the
    longest known prefix wins.

    Example:
        >>> base_modality("acc_lp"), base_modality("acc_body_lp"), base_modality("gyro"), base_modality("pressure")
        ('acc', 'acc_body', 'gyro', None)
    """
    found = _resolve(modality)
    if found is None and _NAME.fullmatch(modality) and _import_catalogue():
        found = _resolve(modality)
    return found


def get_modality(modality: str) -> Modality:
    """The vocabulary entry of a modality, or of the one a derived name comes from (``acc_lp`` -> ``acc``).

    Example:
        >>> get_modality("acc_lp").kind, get_modality("hr").unit
        ('vector', 'bpm')

    Raises:
        KeyError: If the modality is not known and does not derive from a known one.
    """
    base = base_modality(modality)
    if base is None:
        raise KeyError(
            f"Unknown modality {modality!r}; known: {sorted(known_modalities())} (or one of them followed by "
            "_<suffix>, e.g. acc_lp). Add new ones with har_datasets.core.vocabulary.register_modality"
        )
    return _BUILTIN.get(base) or _REGISTERED[base]


def known_modalities() -> dict[str, Modality]:
    """Every known modality by name: the built-in ones, then those registered, in order of registration."""
    return {**_BUILTIN, **_REGISTERED}


def register_modality(name: str, unit: str, *, kind: ModalityKind = "scalar", description: str = "") -> Modality:
    """Add a modality to the vocabulary, for sensors the built-in one does not cover.

    Channels of the new modality can then be declared (``ChannelSpec(placement=..., modality=name, ...)``) and
    selected like any other. Registering the same modality again with the same attributes does nothing, so the
    module that defines a dataset can register at import time and be reloaded.

    Example::

        register_modality("rssi", "dBm", description="received signal strength of the wearable's radio packets")
        register_modality("pir", "1", kind="binary", description="passive infrared motion sensor: 1 while it fires")

    Args:
        name: Lower case letters, digits and underscores, e.g. ``rssi``.
        unit: Canonical unit of its channels (``"1"`` for dimensionless, ``"a.u."`` if unknown).
        kind: What its channels are (see :data:`ModalityKind`).
        description: What it measures (shown in the documentation).

    Returns:
        The registered modality.

    Raises:
        ValueError: If the name is not valid, is a built-in modality, already derives from a known one (``acc_ear``
            is already a name derived from ``acc``), or was registered with other attributes.
    """
    if not _NAME.fullmatch(name):
        raise ValueError(f"Invalid modality name {name!r}: use lower case letters, digits and underscores")
    if kind not in ("vector", "scalar", "binary"):
        raise ValueError(f"Invalid kind {kind!r}: expected 'vector', 'scalar' or 'binary'")
    new = Modality(name, unit, kind, description)
    if name in _BUILTIN:
        raise ValueError(f"{name!r} is a built-in modality")
    if name in _REGISTERED:
        if _REGISTERED[name] != new:
            raise ValueError(f"Modality {name!r} is already registered as {_REGISTERED[name]}")
        return new
    base = _resolve(name)
    if base is not None:
        raise ValueError(f"{name!r} already names a modality derived from {base!r}; choose another name")
    _REGISTERED[name] = new
    return new


GRAVITY = 9.80665

# --------------------------------------------------------------------------------------------
# Placements
# --------------------------------------------------------------------------------------------

#: the built-in body sites; datasets add their own sites (rooms, access points, cameras) with :func:`register_site`
SITES: frozenset[str] = frozenset(
    {
        "head",
        "chest",
        "waist",  # front of the waist / belt
        "hip",
        "lower_back",
        "upper_back",
        "upper_arm",
        "forearm",
        "wrist",
        "hand",
        "thigh",
        "knee",
        "shin",
        "ankle",
        "pocket",  # trouser pocket (phone), side/orientation uncontrolled
    }
)

SIDES: frozenset[str] = frozenset({"left", "right", "dominant", "nondominant"})


@dataclass(frozen=True)
class Site:
    """A placement site: where on the body, or where in the environment, a sensor is.

    Attributes:
        name: The site's name, e.g. ``wrist`` or ``kitchen``.
        on_body: Worn on the body, so it takes a side (``wrist_left``). Sites in the environment (rooms, access points,
            cameras) are used without one.
        description: What or where it is.
        builtin: Whether it is one of :data:`SITES` (else it was added with :func:`register_site`).
    """

    name: str
    on_body: bool = True
    description: str = ""
    builtin: bool = False


#: sites added with :func:`register_site`, in the order they were registered
_REGISTERED_SITES: dict[str, Site] = {}


def _split(placement: str) -> tuple[str, str | None] | None:
    """``(site, side)`` of a placement made of known sites, or None, without importing anything."""
    if placement in SITES or placement in _REGISTERED_SITES:
        return placement, None
    site, _, side = placement.rpartition("_")
    if side in SIDES and (site in SITES or (site in _REGISTERED_SITES and _REGISTERED_SITES[site].on_body)):
        return site, side
    return None


def parse_placement(placement: str) -> tuple[str, str | None]:
    """Split a placement into ``(site, side)``. Raises ``ValueError`` if it is not valid.

    Example:
        >>> parse_placement("wrist_left"), parse_placement("chest")
        (('wrist', 'left'), ('chest', None))
    """
    found = _split(placement)
    if found is None and _import_catalogue():
        found = _split(placement)
    if found is None:
        raise ValueError(
            f"Invalid placement {placement!r}: expected <site> or <site>_<side> with site in "
            f"{sorted(known_sites())} and side in {sorted(SIDES)} (sides only for sites on the body). "
            "Add new sites with har_datasets.core.vocabulary.register_site"
        )
    return found


def known_sites() -> dict[str, Site]:
    """Every known site by name: the built-in ones (sorted), then those registered, in order of registration."""
    return {**{s: Site(s, on_body=True, builtin=True) for s in sorted(SITES)}, **_REGISTERED_SITES}


def register_site(name: str, *, on_body: bool = False, description: str = "") -> Site:
    """Add a placement site to the vocabulary: a place in the environment, or a body site it lacks.

    Sites in the environment (``on_body=False``: rooms, access points, cameras) are placements on their own, used
    without a side: ``kitchen.pir.value``. A body site (``on_body=True``) takes the usual sides, like the built-in
    ones: ``register_site("ear", on_body=True)`` makes ``ear``, ``ear_left`` and ``ear_right`` valid. Registering the
    same site again with the same attributes does nothing.

    Example::

        register_site("kitchen", description="the kitchen of the house")
        register_site("kitchen_ap", description="wireless access point in the kitchen")

    Args:
        name: Lower case letters, digits and underscores.
        on_body: Whether the site is on the body (and so takes a side).
        description: What or where it is (shown in the documentation).

    Returns:
        The registered site.

    Raises:
        ValueError: If the name is not valid, is already a valid placement (a built-in site, or a site and side
            such as ``wrist_left``), or was registered with other attributes.
    """
    if not _NAME.fullmatch(name):
        raise ValueError(f"Invalid site name {name!r}: use lower case letters, digits and underscores")
    new = Site(name, on_body=on_body, description=description)
    if name in _REGISTERED_SITES:
        if _REGISTERED_SITES[name] != new:
            raise ValueError(f"Site {name!r} is already registered as {_REGISTERED_SITES[name]}")
        return new
    if _split(name) is not None:
        raise ValueError(f"{name!r} is already a valid placement")
    _REGISTERED_SITES[name] = new
    return new


# --------------------------------------------------------------------------------------------
# Registrations that travel with the data
# --------------------------------------------------------------------------------------------

#: what :func:`used_vocabulary` returns: ``{"modalities": [...], "sites": [...]}`` (each key only when non-empty)
type VocabularyEntries = dict[str, list[dict[str, str | bool]]]


def used_vocabulary(modalities: Iterable[str], placements: Iterable[str] = ()) -> VocabularyEntries:
    """The registered (not built-in) modalities and sites that channels with these names rely on, as JSON.

    Saved and pickled datasets and windows carry this, and :func:`register_vocabulary` registers it again where they
    are read, so a worker process or a new session knows a dataset's custom sensors without registering them itself.

    Args:
        modalities: Modalities of the channels (derived names such as ``pir_lp`` count as their base, ``pir``).
        placements: Placements of the channels.

    Returns:
        ``{"modalities": [...], "sites": [...]}``, leaving out empty lists (``{}`` for built-in channels only).

    Example:
        >>> used_vocabulary(["acc", "gyro"], ["wrist_left"])
        {}
    """
    mods: dict[str, Modality] = {}
    for m in modalities:
        base = _resolve(m)
        if base is not None and base in _REGISTERED:
            mods[base] = _REGISTERED[base]
    sites: dict[str, Site] = {}
    for p in placements:
        found = _split(p)
        if found is not None and found[0] in _REGISTERED_SITES:
            sites[found[0]] = _REGISTERED_SITES[found[0]]
    out: VocabularyEntries = {}
    if mods:
        out["modalities"] = [
            {"name": m.name, "unit": m.unit, "kind": m.kind, "description": m.description} for m in mods.values()
        ]
    if sites:
        out["sites"] = [{"name": s.name, "on_body": s.on_body, "description": s.description} for s in sites.values()]
    return out


def register_vocabulary(entries: Mapping[str, Iterable[Mapping[str, str | bool]]] | None) -> None:
    """Register the modalities and sites recorded by :func:`used_vocabulary` (what is already known is kept).

    Raises:
        ValueError: If a recorded modality is known here with another kind, or a site with another ``on_body``: the
            data and this process would disagree about what its channels are.
    """
    if not entries:
        return
    for m in entries.get("modalities", ()):
        name, kind = str(m["name"]), str(m.get("kind", "scalar"))
        known = _BUILTIN.get(name) or _REGISTERED.get(name)
        if known is None:
            register_modality(name, str(m.get("unit", "a.u.")), kind=kind, description=str(m.get("description", "")))  # type: ignore[arg-type]
        elif known.kind != kind:
            raise ValueError(f"The data says modality {name!r} is {kind}, but here it is registered as {known.kind}")
    for s in entries.get("sites", ()):
        name, on_body = str(s["name"]), bool(s.get("on_body", False))
        site = _REGISTERED_SITES.get(name)
        if site is None and name not in SITES:
            register_site(name, on_body=on_body, description=str(s.get("description", "")))
        elif site is not None and site.on_body != on_body:
            raise ValueError(f"The data says site {name!r} has on_body={on_body}, but here it is registered otherwise")


def vocabulary_key(modalities: Iterable[str]) -> str:
    """The kinds of the registered modalities among ``modalities``, for cache keys (``""`` for built-in ones only).

    Two sessions that register the same name with different kinds process its channels differently (binary channels
    are skipped by value steps), so a dataset's root fingerprint mixes this in.

    Example:
        >>> vocabulary_key(["acc", "gyro"])
        ''
    """
    kinds = {}
    for m in modalities:
        base = _resolve(m)
        if base is not None and base in _REGISTERED:
            kinds[base] = _REGISTERED[base].kind
    return ",".join(f"{k}:{v}" for k, v in sorted(kinds.items()))
