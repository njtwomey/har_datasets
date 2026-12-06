from __future__ import annotations

from har_datasets.core.config import data_home, get_settings


def test_data_home_is_found_in_a_parent(tmp_path, monkeypatch):
    monkeypatch.delenv("HAR_DATA_HOME", raising=False)
    get_settings.cache_clear()
    (tmp_path / ".data_caches").mkdir()
    (tmp_path / "notebooks").mkdir()
    monkeypatch.chdir(tmp_path / "notebooks")
    try:
        assert data_home() == (tmp_path / ".data_caches").resolve()
        monkeypatch.setenv("HAR_DATA_HOME", str(tmp_path / "elsewhere"))
        get_settings.cache_clear()
        assert data_home() == tmp_path / "elsewhere"
        assert data_home("explicit").name == "explicit"
    finally:
        get_settings.cache_clear()


def test_default_without_any_data_home(tmp_path, monkeypatch):
    monkeypatch.delenv("HAR_DATA_HOME", raising=False)
    get_settings.cache_clear()
    monkeypatch.chdir(tmp_path)
    try:
        found = data_home()
        assert found.name == ".data_caches"
    finally:
        get_settings.cache_clear()
