"""The shared look of every plot: palette, per-class colours and quiet axes.

Colours do one job each. Categorical hues identify channels and classes, in a fixed order that stays tellable
apart under colour-vision deficiencies for neighbouring pairs; past eight classes the hues repeat with a
texture, so every class keeps a unique (hue, hatch) pair rather than an invented ninth hue. Magnitudes use one
blue ramp (light to dark), signed differences use blue against red. Text stays in neutral inks; identity comes
from the coloured mark beside it, and every multi-series plot has a legend.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap

#: categorical hues, in this order (blue, orange, aqua, yellow, magenta, green, violet, red)
SERIES: tuple[str, ...] = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
#: textures that keep classes 9-32 distinct once the hues repeat
HATCHES: tuple[str, ...] = ("", "////", "\\\\\\\\", "xxxx")
#: one-hue ramp for magnitudes (confusion matrices), light to dark
BLUES: tuple[str, ...] = (
    "#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
    "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e",
)  # fmt: skip
#: signed differences: better, neutral, worse
BETTER, NEUTRAL, WORSE = "#257de0", "#efefef", "#ec4647"
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
#: de-emphasised marks (context points, unlabelled stretches)
MUTED = "#d9d9d9"
SURFACE = "#ffffff"


@dataclass(frozen=True)
class ClassStyle:
    """How one class is drawn: a hue and, past eight classes, a hatch texture."""

    colour: str
    hatch: str


def class_styles(classes: Sequence[str]) -> dict[str, ClassStyle]:
    """A fixed style per class, by its position in ``classes``.

    Pass the dataset's full class list (``ds.classes``, ``windows.classes``), not just the classes in view, so a
    class keeps its colour from plot to plot.
    """
    n = len(SERIES)
    return {c: ClassStyle(SERIES[i % n], HATCHES[(i // n) % len(HATCHES)]) for i, c in enumerate(classes)}


def sequential_cmap() -> LinearSegmentedColormap:
    """White to dark blue, for magnitudes in [0, max]."""
    return LinearSegmentedColormap.from_list("har_blues", [SURFACE, *BLUES])


def style_axes(ax: Axes, *, grid: Literal["x", "y", "both"] | None = "y") -> Axes:
    """Recessive axes: no top/right spines, hairline grey axis and grid, secondary-ink ticks and labels."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(1)
    ax.tick_params(colors=AXIS, labelcolor=INK_SECONDARY, length=3)
    ax.xaxis.label.set_color(INK_SECONDARY)
    ax.yaxis.label.set_color(INK_SECONDARY)
    ax.title.set_color(INK)
    if grid is None:
        ax.grid(False)
    else:
        ax.grid(axis=grid, color=GRID, linewidth=1, linestyle="-")
        ax.set_axisbelow(True)
    return ax


def new_axes(ax: Axes | None, figsize: tuple[float, float]) -> Axes:
    """``ax``, or the axes of a new figure."""
    if ax is not None:
        return ax
    import matplotlib.pyplot as plt

    _, created = plt.subplots(figsize=figsize, layout="constrained")
    return created


def title(ax: Axes, text: str, *, pad: float | None = None) -> None:
    """Left-aligned title in primary ink (``pad``: points above the axes, e.g. from :func:`legend_above`)."""
    ax.set_title(text, loc="left", fontsize="medium", color=INK, pad=pad)


def legend_above(ax: Axes, handles: Sequence[Artist] | None = None, *, ncols: int = 4) -> float | None:
    """A legend above the plot, right-aligned, so it never covers data.

    Returns:
        The title pad (points) that keeps a left-aligned title above the legend, or None without a legend.
    """
    n = len(handles) if handles is not None else len(ax.get_legend_handles_labels()[0])
    if n == 0:
        return None
    ncols = max(1, min(ncols, n))
    if handles is None:
        handles = ax.get_legend_handles_labels()[0]
    ax.legend(handles=handles, frameon=False, loc="lower right", bbox_to_anchor=(1, 1), fontsize="small",
              borderaxespad=0.2, ncols=ncols)  # fmt: skip
    return 6.0 + 13.0 * -(-n // ncols)
