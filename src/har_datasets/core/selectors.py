"""Checks for the names a selector asks for: a step's modalities, a filter's classes, the channels to exclude, ...

One rule everywhere (``Select``, ``Exclude``, ``Filter``, ``Relabel``, the value steps' ``modalities``, ...):

* a name the vocabulary does not know is a typo: :class:`ValueError` (``modalities=["gyroo"]``);
* a known name that this dataset happens to lack is not an error, because standard flows are applied to many datasets
  and not every dataset has every sensor or class: a :class:`UserWarning` says it was ignored.

``None`` still means "all", and names without a vocabulary (axes, subjects, the classes of tasks other than the
activity) can only be checked against the dataset, so an absent one warns.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable

from har_datasets.core.activities import ACTIVITIES, ACTIVITY_GROUPS
from har_datasets.core.vocabulary import base_modality, known_sites, parse_placement


def is_modality(name: str) -> bool:
    """Whether ``name`` is a known modality or derives from one (``acc_lp``)."""
    return base_modality(name) is not None


def is_site(name: str) -> bool:
    """Whether ``name`` is a known site (built-in or registered)."""
    return name in known_sites()


def is_placement(name: str) -> bool:
    """Whether ``name`` is a valid placement (``wrist``, ``wrist_left``, a registered room)."""
    try:
        parse_placement(name)
    except ValueError:
        return False
    return True


def is_channel(name: str) -> bool:
    """Whether ``name`` is a well-formed channel name: ``<placement>.<modality>.<axis>`` with known parts."""
    parts = name.split(".")
    return len(parts) == 3 and all(parts) and is_placement(parts[0]) and is_modality(parts[1])


def is_activity(name: str) -> bool:
    """Whether ``name`` is a canonical activity or a coarse activity group."""
    return name in ACTIVITIES or name in ACTIVITY_GROUPS


def check_names(
    what: str,
    names: Iterable[str] | None,
    present: Iterable[str],
    *,
    known: Callable[[str], bool] | None,
    where: str,
    warn: bool = True,
) -> list[str]:
    """Check the names a selector asks for against the vocabulary and against what a dataset has.

    Args:
        what: What the names are, for messages (``"modalities"``, ``"classes"``, ...).
        names: The names asked for (None: all; nothing to check).
        present: The names the dataset has.
        known: Whether a name is in the vocabulary (None: there is no vocabulary for these names).
        where: Who asks and on what, for messages (``"Lowpass on pamap2"``).
        warn: Whether to warn about names the dataset lacks (not for a step's default names, which apply to those
            present).

    Returns:
        The names asked for that the dataset lacks (each was warned about, with ``warn``).

    Raises:
        ValueError: If a name is not in the vocabulary (a typo).
    """
    if names is None:
        return []
    asked = [names] if isinstance(names, str) else list(names)
    have = set(present)
    absent = [n for n in dict.fromkeys(asked) if n not in have]
    if not absent:
        return []
    if known is not None:
        unknown = [n for n in absent if not known(n)]
        if unknown:
            raise ValueError(
                f"{where}: unknown {what} {unknown} (not in the vocabulary: a typo?); this dataset has {sorted(have)}"
            )
    if warn:
        warnings.warn(
            f"{where}: {what} {absent} not in this dataset (it has {sorted(have)}); ignored", UserWarning, stacklevel=3
        )
    return absent
