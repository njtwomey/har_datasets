"""Cross-dataset transfer: harmonise sensors and labels, train on A, test on B.

Run with ``uv run python -m demo.cross_dataset --train harth --test har70plus --sites '["thigh"]'``.
"""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, CliApp, SettingsConfigDict

import har_datasets as hd
from har_datasets.models import build_model


class CrossDatasetDemo(BaseSettings):
    """Train on one dataset and evaluate on another in a shared channel/label space."""

    model_config = SettingsConfigDict(cli_parse_args=True, cli_kebab_case=True)

    train: str = Field("harth", description="Training dataset")
    test: str = Field("har70plus", description="Test dataset")
    sites: list[str] = Field(default_factory=lambda: ["thigh", "lower_back"], description="Shared sensor sites")
    fs: float = Field(50.0, description="Common sampling rate")

    def cli_cmd(self) -> None:
        """Run the demo."""
        hd.enable_logging("INFO")
        a, b = hd.harmonise([hd.load(self.train), hd.load(self.test)], fs=self.fs, sites=self.sites)
        print("shared channels:", a.channel_names)
        print("shared classes:", a.classes)
        wa, wb = a.window(2.56, 1.28), b.window(2.56, 1.28)
        model = build_model("rf_hand_crafted", fs=self.fs)
        ev = hd.fit_evaluate_transfer(wa, wb, model)
        print(ev.folds.round(3).to_string(index=False))
        print(ev.confusion_matrix().round(2).to_string())


if __name__ == "__main__":
    CliApp.run(CrossDatasetDemo)
