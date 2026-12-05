from __future__ import annotations

from pydantic_settings import CliApp

from har_datasets.cli import Har


def test_datasets_command(capsys):
    CliApp.run(Har, cli_args=["datasets"])
    out = capsys.readouterr().out
    assert "usc_had" in out


def test_info_command(capsys):
    CliApp.run(Har, cli_args=["info", "usc_had"])
    assert '"name": "usc_had"' in capsys.readouterr().out
