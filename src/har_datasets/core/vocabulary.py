"""Controlled vocabularies shared by every dataset.

Everything a dataset exposes is expressed in these terms so that datasets can be compared and
combined:

* **Modalities** and their canonical SI units.
* **Placements**: ``<site>`` or ``<site>_<side>``, e.g. ``wrist_right``, ``chest``, ``thigh_dominant``.
* **Activities**: a flat set of fine-grained canonical labels, each assigned to one coarse
  group. The coarse groups are the level at which datasets are usually harmonised.
"""

from __future__ import annotations

# --------------------------------------------------------------------------------------------
# Modalities
# --------------------------------------------------------------------------------------------

#: modality -> canonical unit. Loaders convert raw values into these units where the source
#: documents its units; otherwise the channel's unit is recorded as "a.u.".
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

GRAVITY = 9.80665

# --------------------------------------------------------------------------------------------
# Placements
# --------------------------------------------------------------------------------------------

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


def parse_placement(placement: str) -> tuple[str, str | None]:
    """Split a placement into ``(site, side)``. Raises ``ValueError`` if it is not valid."""
    if placement in SITES:
        return placement, None
    site, _, side = placement.rpartition("_")
    if site in SITES and side in SIDES:
        return site, side
    raise ValueError(
        f"Invalid placement {placement!r}: expected <site> or <site>_<side> with site in "
        f"{sorted(SITES)} and side in {sorted(SIDES)}"
    )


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
