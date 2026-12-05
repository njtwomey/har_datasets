"""Named, standard flows. Use them as-is, or as starting points via ``model_copy(update=...)``."""

from __future__ import annotations

from har_datasets.flows.flow import Flow, Ticker, Window
from har_datasets.flows.steps import AddMagnitude, Relabel, Resample, Select, SeparateGravity
from har_datasets.transforms.windowing import Scale

_STANDARD_WINDOW = Window(size=2.56, step=1.28)

#: name -> flow
FLOWS: dict[str, Flow] = {
    "standard": Flow(
        description="Accelerometer + gyroscope at 50 Hz; 2.56 s windows with 50% overlap (the UCI-HAR convention).",
        steps=[Select(modalities=["acc", "gyro"]), Resample(fs=50)],
        window=_STANDARD_WINDOW,
    ),
    "acc_only": Flow(
        description="Accelerometer only at 50 Hz; 2.56 s windows with 50% overlap.",
        steps=[Select(modalities=["acc"]), Resample(fs=50)],
        window=_STANDARD_WINDOW,
    ),
    "body_gravity": Flow(
        description="As 'standard', with the accelerometer split into body and gravity components (0.3 Hz).",
        steps=[Select(modalities=["acc", "gyro"]), Resample(fs=50), SeparateGravity()],
        window=_STANDARD_WINDOW,
    ),
    "orientation_invariant": Flow(
        description="Only the per-sensor vector magnitudes of accelerometer and gyroscope, at 50 Hz.",
        steps=[
            Select(modalities=["acc", "gyro"]),
            Resample(fs=50),
            AddMagnitude(modalities=["acc", "gyro"]),
            Select(axes=["norm"]),
        ],
        window=_STANDARD_WINDOW,
    ),
    "coarse": Flow(
        description="As 'standard', with activities mapped to their coarse groups (for cross-dataset work).",
        steps=[Select(modalities=["acc", "gyro"]), Resample(fs=50), Relabel(mapping="coarse")],
        window=_STANDARD_WINDOW,
    ),
    "multiscale": Flow(
        description=(
            "Accelerometer + gyroscope at 50 Hz on a 1 s ticker: at every tick the last 1 s and 5 s (50 Hz) and "
            "the last 20 s (decimated to 10 Hz), labelled by the 1 s window."
        ),
        steps=[Select(modalities=["acc", "gyro"]), Resample(fs=50)],
        window=Ticker(every=1.0, scales=[Scale(size=1.0), Scale(size=5.0), Scale(size=20.0, fs=10.0)]),
    ),
    "free_living": Flow(
        description="Accelerometer at 30 Hz with 10 s non-overlapping windows (wrist / free-living convention).",
        steps=[Select(modalities=["acc"]), Resample(fs=30)],
        window=Window(size=10.0, step=10.0),
    ),
}


def get_flow(name: str) -> Flow:
    """A named flow from :data:`FLOWS`.

    Raises:
        KeyError: If the name is unknown.
    """
    try:
        return FLOWS[name]
    except KeyError:
        raise KeyError(f"Unknown flow {name!r}; available: {sorted(FLOWS)}") from None
