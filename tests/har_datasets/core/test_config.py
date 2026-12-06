from __future__ import annotations

import pytest

from har_datasets.core.config import data_home, find_env_file, get_settings


@pytest.fixture
def no_settings(monkeypatch):
    """No HAR_DATA_HOME in the environment; settings re-read on every call."""
    monkeypatch.delenv("HAR_DATA_HOME", raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_data_home_is_found_in_a_parent_inside_the_project(tmp_path, monkeypatch, no_settings):
    (tmp_path / "pyproject.toml").write_text("")  # the project root
    (tmp_path / ".data_caches").mkdir()
    (tmp_path / "notebooks").mkdir()
    monkeypatch.chdir(tmp_path / "notebooks")
    assert data_home() == (tmp_path / ".data_caches").resolve()
    monkeypatch.setenv("HAR_DATA_HOME", str(tmp_path / "elsewhere"))
    get_settings.cache_clear()
    assert data_home() == tmp_path / "elsewhere"
    assert data_home("explicit") == (tmp_path / "notebooks" / "explicit").resolve()


def test_data_home_is_not_taken_from_outside_the_project(tmp_path, monkeypatch, no_settings):
    """A .data_caches above the project root (where pickles could be planted) is never used."""
    (tmp_path / ".data_caches").mkdir()
    project = tmp_path / "project"
    (project / "notebooks").mkdir(parents=True)
    (project / ".git").mkdir()
    monkeypatch.chdir(project / "notebooks")
    assert data_home() == (project / "notebooks" / ".data_caches").resolve()
    # without any project marker, only the working directory is searched
    (tmp_path / "loose" / "sub").mkdir(parents=True)
    (tmp_path / "loose" / ".data_caches").mkdir()
    monkeypatch.chdir(tmp_path / "loose" / "sub")
    assert data_home() == (tmp_path / "loose" / "sub" / ".data_caches").resolve()


def test_default_without_any_data_home_is_absolute(tmp_path, monkeypatch, no_settings):
    monkeypatch.chdir(tmp_path)
    found = data_home()
    assert found.is_absolute() and found == (tmp_path / ".data_caches").resolve()
    monkeypatch.setenv("HAR_DATA_HOME", "relative/home")
    get_settings.cache_clear()
    assert data_home() == (tmp_path / "relative" / "home").resolve()


def test_env_file_is_found_up_to_the_project_root(tmp_path, monkeypatch, no_settings):
    (tmp_path / "pyproject.toml").write_text("")
    (tmp_path / ".env").write_text("HAR_DATA_HOME=data\nHAR_LOG_LEVEL=DEBUG\n")
    (tmp_path / "notebooks").mkdir()
    monkeypatch.chdir(tmp_path / "notebooks")
    assert find_env_file() == (tmp_path / ".env").resolve()
    assert get_settings().log_level == "DEBUG"
    # a relative data home in .env is relative to the .env file, not to the working directory
    assert data_home() == (tmp_path / "data").resolve()


def test_env_file_above_the_project_is_ignored(tmp_path, monkeypatch, no_settings):
    (tmp_path / ".env").write_text("HAR_LOG_LEVEL=DEBUG\n")
    (tmp_path / "project").mkdir()
    (tmp_path / "project" / "pyproject.toml").write_text("")
    monkeypatch.chdir(tmp_path / "project")
    assert find_env_file() is None
    assert get_settings().log_level == "INFO"
