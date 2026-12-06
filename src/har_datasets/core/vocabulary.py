"""Controlled vocabularies shared by every dataset.

Everything a dataset exposes is expressed in these terms so that datasets can be compared and
combined:

* **Modalities** and their canonical SI units (derived names such as ``acc_lp`` extend them).
* **Placements**: ``<site>`` or ``<site>_<side>``, e.g. ``wrist_right``, ``chest``, ``thigh_dominant``.
* **Activities**: a flat set of fine-grained canonical labels, each assigned to one coarse
  group. The coarse groups are the level at which datasets are usually harmonised.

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
Saved datasets and windows record only names, so when a name is not known the vocabulary imports the built-in
catalogue (whose modules register what they use) before giving up.
"""

from __future__ import annotations

import importlib
import re
import sys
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
#: channel name)
_NAME = re.compile(r"^[a-z][a-z0-9_]*$")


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
    if not _NAME.match(modality):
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
    if found is None and _NAME.match(modality) and _import_catalogue():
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
    if not _NAME.match(name):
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
    if not _NAME.match(name):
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
# Activities
# --------------------------------------------------------------------------------------------

#: coarse group -> description
ACTIVITY_GROUPS: dict[str, str] = {
    "lying": "Lying down, sleeping",
    "sitting": "Sitting (any sedentary seated activity without dominant arm movement)",
    "standing": "Standing still",
    "walking": "Walking on level ground (any direction / pace / aid)",
    "stairs_up": "Ascending stairs",
    "stairs_down": "Descending stairs",
    "stairs": "Stairs, direction not annotated",
    "running": "Running and jogging",
    "cycling": "Cycling, including stationary bikes",
    "jumping": "Jumping, rope skipping",
    "elevator": "Riding an elevator",
    "transition": "Postural transitions (sit-to-stand, ...)",
    "exercise": "Gym and calisthenic exercises",
    "sport": "Ball sports and games",
    "household": "Household chores",
    "eating_drinking": "Eating and drinking",
    "personal_care": "Personal hygiene and grooming",
    "desk_work": "Typing, writing, computer work",
    "transport": "Driving and riding vehicles",
    "other": "Anything else",
}

#: canonical fine-grained activity -> coarse group
ACTIVITIES: dict[str, str] = {
    # lying
    "lying": "lying",
    "lying_back": "lying",
    "lying_side": "lying",
    "sleeping": "lying",
    # sitting
    "sitting": "sitting",
    "watching_tv": "sitting",
    # standing
    "standing": "standing",
    # walking
    "walking": "walking",
    "walking_left": "walking",
    "walking_right": "walking",
    "walking_treadmill": "walking",
    "walking_treadmill_incline": "walking",
    "nordic_walking": "walking",
    "shuffling": "walking",
    # stairs
    "stairs_up": "stairs_up",
    "stairs_down": "stairs_down",
    "stairs": "stairs",
    # running
    "running": "running",
    "jogging": "running",
    "running_treadmill": "running",
    # cycling
    "cycling": "cycling",
    "cycling_standing": "cycling",
    "cycling_inactive": "cycling",
    "cycling_standing_inactive": "cycling",
    "exercise_bike_horizontal": "cycling",
    "exercise_bike_vertical": "cycling",
    # jumping
    "jumping": "jumping",
    "jumping_front_back": "jumping",
    "jumping_sideways": "jumping",
    "jumping_jacks": "jumping",
    "rope_jumping": "jumping",
    # elevator
    "elevator_up": "elevator",
    "elevator_down": "elevator",
    "elevator_standing": "elevator",
    "elevator_moving": "elevator",
    # transitions
    "stand_to_sit": "transition",
    "sit_to_stand": "transition",
    "sit_to_lie": "transition",
    "lie_to_sit": "transition",
    "stand_to_lie": "transition",
    "lie_to_stand": "transition",
    # exercise
    "stepper": "exercise",
    "cross_trainer": "exercise",
    "rowing": "exercise",
    "waist_bends_forward": "exercise",
    "arms_frontal_elevation": "exercise",
    "knees_bending": "exercise",
    "knees_bending_forward": "exercise",
    "knees_to_breast": "exercise",
    "heels_to_backside": "exercise",
    "rotation_on_knees": "exercise",
    "trunk_twist_arms_outstretched": "exercise",
    "trunk_twist_elbows_bent": "exercise",
    "trunk_lower_body_opposite_twist": "exercise",
    "waist_rotation": "exercise",
    "waist_bends_opposite_hand": "exercise",
    "reach_heels_backwards": "exercise",
    "lateral_bend": "exercise",
    "lateral_bend_arm_up": "exercise",
    "forward_stretching": "exercise",
    "arms_lateral_elevation": "exercise",
    "arms_frontal_crossing": "exercise",
    "shoulders_high_rotation": "exercise",
    "shoulders_low_rotation": "exercise",
    "arms_inner_rotation": "exercise",
    # mex
    "knee_rolling": "exercise",
    "bridging": "exercise",
    "pelvic_tilt": "exercise",
    "clamshell": "exercise",
    "repeated_extension_in_lying": "exercise",
    "prone_punches": "exercise",
    "superman": "exercise",
    # sport
    "soccer": "sport",
    "basketball": "sport",
    "kicking_ball": "sport",
    "playing_catch": "sport",
    "dribbling": "sport",
    # hang_time_har
    "basketball_shot": "sport",  # jump shot or set shot at the basket (incl. free throws)
    "basketball_layup": "sport",  # running layup: dribble/step in and lay the ball up close to the basket
    "basketball_pass": "sport",  # passing the ball to a teammate
    "basketball_rebound": "sport",  # jumping to catch the ball after a missed shot
    # household
    "vacuuming": "household",
    "ironing": "household",
    "folding_laundry": "household",
    "house_cleaning": "household",
    # eating / drinking
    "eating_soup": "eating_drinking",
    "eating_chips": "eating_drinking",
    "eating_pasta": "eating_drinking",
    "eating_sandwich": "eating_drinking",
    "drinking": "eating_drinking",
    # personal care
    "brushing_teeth": "personal_care",
    # desk work
    "computer_work": "desk_work",
    "typing": "desk_work",
    "writing": "desk_work",
    # transport
    "car_driving": "transport",
    # other
    "clapping": "other",
    "other": "other",
    # daphnet_fog
    "freezing_of_gait": "other",  # Parkinsonian freezing of gait: stepping arrested despite intent to walk
    # ku_har
    "talking_sitting": "sitting",  # talking with hand gestures while seated
    "talking_standing": "standing",  # talking with hand gestures while standing (may shift on the spot)
    "sit_stand_repeated": "transition",  # repeatedly standing up and sitting down
    "lie_stand_repeated": "transition",  # repeatedly lying down and standing up
    "picking_up": "other",  # picking an object up from the floor
    "push_ups": "exercise",
    "sit_ups": "exercise",
    "walking_backward": "walking",
    "walking_circle": "walking",  # walking along a circular path
    "table_tennis": "sport",
    # ntnu_har_children
    "transition": "transition",  # unspecified transition between postures/activities
    "bending": "standing",  # bending forward from standing; the NTNU-HAR models merge it into standing
    # vtt_coniot
    "roller_painting": "other",  # painting a wall with a paint roller
    "spray_painting": "other",  # spraying paint on a wall (mimicked with a tube)
    "levelling_paint": "other",  # spreading screed or paint on a wall with a levelling tool
    "stairs_short_flight": "stairs",  # up a 3-step stair, turn around, back down, repeated
    "jumping_down_steps": "other",  # up a 3-step stair, turn around, jump down the steps, repeated
    "overhead_work_reclined": "other",  # working with the hands up while laying back on a mid-level surface
    "overhead_work_high": "other",  # standing, working with the hands above the head
    "overhead_work_low": "other",  # standing, working with the hands at head or shoulder level
    "crouching_floor_work": "other",  # placing floor tiles while crouching
    "kneeling_floor_work": "other",  # placing floor tiles while kneeling
    "pushing_cart": "walking",  # walking while pushing a cart
    "walking_winding": "walking",  # walking a slalom around cones
    # opportunity (mid-level gestures; "Drink from Cup" reuses drinking). Kept distinct per door/drawer
    # so the standard 17-gesture benchmark is preserved.
    "open_door_1": "other",  # open the first of two doors of the room
    "open_door_2": "other",  # open the second door
    "close_door_1": "other",
    "close_door_2": "other",
    "open_fridge": "household",
    "close_fridge": "household",
    "open_dishwasher": "household",
    "close_dishwasher": "household",
    "open_drawer_top": "household",
    "close_drawer_top": "household",
    "open_drawer_middle": "household",
    "close_drawer_middle": "household",
    "open_drawer_lower": "household",
    "close_drawer_lower": "household",
    "clean_table": "household",  # wipe the table
    "toggle_switch": "other",  # flip a light switch on or off
    # gotov
    "lying_left": "lying",  # lying on the left side
    "lying_right": "lying",  # lying on the right side
    "sitting_feet_up": "sitting",  # sitting on a couch with the legs up on it (reading a newspaper)
    "stepping_up_down": "stairs",  # repeatedly stepping up onto and down from a single step
    "washing_dishes": "household",
    "stacking_shelves": "household",  # putting books on shelves
    "walking_slow": "walking",  # walking at a self-selected slow pace
    "walking_fast": "walking",  # walking at a self-selected fast pace
    # sphere_challenge
    "walking_carrying": "walking",  # walking while carrying a load
    "kneeling": "other",  # kneeling on one or both knees (static)
    "squatting": "other",  # squatting on the feet, knees fully bent (static)
    "turning": "transition",  # turning on the spot (SPHERE counts it among its posture-to-posture transitions)
    "stand_to_bend": "transition",  # bending forward from standing
    "bend_to_stand": "transition",  # straightening up from a forward bend
    "stand_to_kneel": "transition",
    "kneel_to_stand": "transition",
}


def activity_group(activity: str) -> str:
    """Coarse group of a canonical activity.

    Raises:
        KeyError: If the activity is not in the vocabulary.
    """
    try:
        return ACTIVITIES[activity]
    except KeyError:
        raise KeyError(f"Unknown activity {activity!r}; add it to har_datasets.vocabulary.ACTIVITIES") from None


def _check() -> None:
    bad = {a: g for a, g in ACTIVITIES.items() if g not in ACTIVITY_GROUPS}
    if bad:
        raise AssertionError(f"Activities assigned to unknown groups: {bad}")


_check()
