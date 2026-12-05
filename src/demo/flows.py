"""How preprocessing composes.

There is no computation graph. Every step is a pure function ``HARDataset -> HARDataset`` that returns a
new dataset, and windowing turns a dataset into ``Windows``. You can compose steps three equivalent ways:

1. functions from :mod:`har_datasets.transforms`;
2. the fluent methods on :class:`HARDataset` (``select``, ``resample``, ``relabel``, ``filter``, ``window``);
3. a declarative :class:`~har_datasets.transforms.Flow`: the same steps as pydantic models, which can be
   saved as JSON, put in a config, logged with results, and used as a cache key.

Run with ``uv run python -m demo.flows``.
"""

from __future__ import annotations

import numpy as np
from pydantic import Field
from pydantic_settings import BaseSettings, CliApp, SettingsConfigDict

import har_datasets as hd
from har_datasets import flows as F
from har_datasets import transforms as T


class FlowsDemo(BaseSettings):
    """Show the three equivalent ways of composing preprocessing."""

    model_config = SettingsConfigDict(cli_parse_args=True, cli_kebab_case=True)

    dataset: str = Field("usc_had", description="Dataset name")

    def cli_cmd(self) -> None:
        """Run the demo."""
        hd.enable_logging("DEBUG")
        ds = hd.load(self.dataset)

        # 1. Plain functions.
        a = T.resample(ds.select(modalities=["acc"]), 50)
        a = T.add_magnitude(T.separate_gravity(a), modalities=["acc_body", "acc_grav"])
        wa = T.make_windows(a, size=2.56, step=1.28)

        # 2. Fluent methods (same functions underneath).
        b = ds.select(modalities=["acc"]).resample(50)
        b = T.add_magnitude(T.separate_gravity(b), modalities=["acc_body", "acc_grav"])
        wb = b.window(2.56, 1.28)

        # 3. Declarative flow.
        flow = F.Flow(
            steps=[
                F.Select(modalities=["acc"]),
                F.Resample(fs=50),
                F.SeparateGravity(cutoff=0.3),
                F.AddMagnitude(modalities=["acc_body", "acc_grav"]),
            ],
            window=F.Window(size=2.56, step=1.28),
        )
        wc = flow(ds)

        assert np.array_equal(wa.X, wb.X) and np.array_equal(wb.X, wc.X)
        print("All three give", wc, "with channels", wc.channel_names)

        # Flows are data: serialise, store, reload.
        text = flow.model_dump_json(indent=2)
        print(text)
        same = F.Flow.model_validate_json(text)
        assert same == flow

        # Labels compose too: coarse groups, merges, drops.
        coarse = F.Flow(steps=[*flow.steps, F.Relabel(mapping="coarse")], window=flow.window)
        print("coarse classes:", sorted(set(coarse(ds).y)))


if __name__ == "__main__":
    CliApp.run(FlowsDemo)
