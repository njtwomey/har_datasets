from __future__ import annotations

import hashlib
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from pydantic_settings import CliApp

from har_datasets.cli import Har, answers
from har_datasets.core.config import cache_dir, processed_dir, raw_dir, results_dir
from har_datasets.core.info import RemoteFile
from har_datasets.datasets.registry import _REGISTRY


def _run(*args: str) -> None:
    CliApp.run(Har, cli_args=list(args))


def _line(out: str, name: str) -> str:
    return next(line for line in out.splitlines() if f" {name} " in line)


def test_datasets_command(home, capsys):
    _run("datasets")
    out = capsys.readouterr().out
    assert "usc_had" in out
    assert _line(out, "synthetic").startswith(" ")  # nothing is prepared in a new data home
    _run("prepare", "synthetic")
    capsys.readouterr()
    _run("datasets")
    assert _line(capsys.readouterr().out, "synthetic").startswith("*")


def test_info_command(capsys):
    _run("info", "usc_had")
    assert '"name": "usc_had"' in capsys.readouterr().out


@pytest.fixture
def broken(monkeypatch):
    """A registered dataset whose conversion fails."""
    from tests.conftest import SYNTH_INFO, SyntheticBuilder

    class Broken(SyntheticBuilder):
        info = SYNTH_INFO.model_copy(update={"name": "broken"})

        def generate_sessions(self, root):
            raise RuntimeError("corrupt archive")

    monkeypatch.setitem(_REGISTRY, "broken", Broken)
    return "broken"


def test_prepare_stops_at_the_first_failure(home, broken):
    with pytest.raises(RuntimeError, match="corrupt archive"):
        _run("prepare", broken, "synthetic")
    assert not list(processed_dir("synthetic").glob("*/dataset.json"))


def test_prepare_keep_going(home, broken):
    with pytest.raises(SystemExit, match="Failed to prepare 1 of 2 datasets: broken"):
        _run("prepare", "--keep-going", broken, "synthetic")
    assert list(processed_dir("synthetic").glob("*/dataset.json"))  # prepared despite the failure before it


def test_prepare_refuses_unknown_names_before_starting(home):
    with pytest.raises(SystemExit, match="Unknown datasets \\['nope'\\]"):
        _run("prepare", "synthetic", "nope")
    assert not processed_dir("synthetic").exists()


def test_checksums(home, monkeypatch, capsys):
    from tests.conftest import SYNTH_INFO, SyntheticBuilder

    content = b"the published archive"
    files = (
        RemoteFile(url="https://example.org/a.zip", filename="a.zip", sha256=hashlib.sha256(content).hexdigest()),
        RemoteFile(url="https://example.org/b.zip", filename="b.zip", sha256="0" * 64),
    )

    class Pinned(SyntheticBuilder):
        info = SYNTH_INFO.model_copy(update={"name": "pinned", "files": files})

    monkeypatch.setitem(_REGISTRY, "pinned", Pinned)
    raw = raw_dir("pinned")
    raw.mkdir(parents=True)
    (raw / "a.zip").write_bytes(content)
    _run("checksums", "pinned")
    out = capsys.readouterr().out
    assert _line(out, "pinned:").startswith("ok") and "a.zip" in _line(out, "pinned:")
    assert "missing   pinned: b.zip" in out
    (raw / "b.zip").write_bytes(b"something else")
    with pytest.raises(SystemExit, match="1 of 2 files differ"):
        _run("checksums", "pinned")
    assert "MISMATCH  pinned: b.zip" in capsys.readouterr().out


KB = 1024


@pytest.fixture
def filled(home, tmp_path):
    """One file of 1 KB in each place ``har clean`` can empty, and one outside the data home."""
    files = {
        "cache": cache_dir() / "flows" / "windows" / "a.npz",
        "raw": raw_dir("synthetic") / "extracted" / "a.csv",
        "processed": processed_dir("synthetic") / "v1" / "data.parquet",
        "results": results_dir("benchmark", "smoke") / "summary.csv",
        "outside": tmp_path / "keep.txt",
    }
    for path in files.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"0" * KB)
    return files


def test_clean_without_a_choice_only_shows_sizes(filled, capsys):
    _run("clean")
    out = capsys.readouterr().out
    assert all(path.exists() for path in filled.values())
    assert "--cache" in out and "1.0 KB" in out
    assert "Nothing deleted" in out


def test_clean_dry_run_deletes_nothing(filled, capsys):
    _run("clean", "--all", "--dry-run")
    out = capsys.readouterr().out
    assert all(path.exists() for path in filled.values())
    assert "would delete prepared datasets" in out
    assert "Would free 4.0 KB" in out


def test_clean_deletes_only_what_is_chosen(filled, capsys):
    _run("clean", "--cache", "--raw")
    assert not filled["cache"].exists() and not filled["raw"].exists()
    assert filled["processed"].exists() and filled["results"].exists()
    assert cache_dir().is_dir()  # emptied, not removed (it may be a link to another disk)
    assert "Freed 2.0 KB" in capsys.readouterr().out
    _run("clean", "--all")
    assert [k for k, path in filled.items() if path.exists()] == ["outside"]
    assert "Freed 2.0 KB" in capsys.readouterr().out


def test_clean_keeps_linked_directories(filled, tmp_path):
    elsewhere = tmp_path / "big_disk"
    elsewhere.mkdir()
    (elsewhere / "archive.zip").write_bytes(b"0" * KB)
    (raw_dir("synthetic") / "linked").symlink_to(elsewhere)
    _run("clean", "--raw")
    assert (elsewhere / "archive.zip").exists()  # a link is removed, never followed
    assert not (raw_dir("synthetic")).exists()


class _Server(BaseHTTPRequestHandler):
    """/ok answers HEAD and GET; /no-head refuses HEAD but serves a ranged GET; anything else is gone."""

    def do_HEAD(self):
        self.send_response(200 if self.path == "/ok" else 405 if self.path == "/no-head" else 404)
        self.end_headers()

    def do_GET(self):
        if self.path in ("/ok", "/no-head"):
            ranged = self.headers.get("Range") == "bytes=0-0"
            self.send_response(206 if ranged else 200)
            self.end_headers()
            self.wfile.write(b"P")
        else:
            self.send_error(404)

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Server)
    thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)  # quick stop
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def test_answers(server):
    assert answers(f"{server}/ok") == (True, "HTTP 200")
    assert answers(f"{server}/no-head") == (True, "HTTP 206")  # HEAD refused: the first byte instead
    assert answers(f"{server}/gone") == (False, "HTTP 404")
    ok, reason = answers("http://127.0.0.1:9/nothing-listens-here", timeout=5, pause=0)
    assert not ok and reason


def test_answers_tries_again_after_a_server_error(server, monkeypatch):
    calls, busy = [], [2]  # the first HEAD and GET fail as an overloaded server's would
    real = urllib.request.urlopen

    def flaky(request, timeout):
        calls.append(request.get_method())
        if busy[0]:
            busy[0] -= 1
            raise urllib.error.HTTPError(request.full_url, 503, "busy", {}, None)
        return real(request, timeout=timeout)

    monkeypatch.setattr(urllib.request, "urlopen", flaky)
    assert answers(f"{server}/ok", pause=0) == (True, "HTTP 200")
    assert calls == ["HEAD", "GET", "HEAD"]
    calls.clear()
    assert answers(f"{server}/gone", pause=0, retries=3) == (False, "HTTP 404")  # a 404 is final: no retry
    assert calls == ["HEAD", "GET"]


def test_urls_command(server, monkeypatch, capsys):
    from tests.conftest import SYNTH_INFO, SyntheticBuilder

    files = (
        RemoteFile(url=f"{server}/ok", filename="a.zip"),
        RemoteFile(url=f"{server}/gone", filename="b.zip", mirrors=(f"{server}/no-head",)),
    )

    class Linked(SyntheticBuilder):
        info = SYNTH_INFO.model_copy(update={"name": "linked", "files": files})

    monkeypatch.setitem(_REGISTRY, "linked", Linked)
    with pytest.raises(SystemExit, match=r"1 of 3 download links do not answer: \['http://127.0.0.1:\d+/gone'\]"):
        _run("urls", "linked", "--interval", "0")
    out = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in out] == ["ok", "DEAD", "ok"]
    assert "linked: b.zip" in out[1] and "(HTTP 404)" in out[1]

    class Fine(SyntheticBuilder):
        info = SYNTH_INFO.model_copy(update={"name": "fine", "files": files[:1]})

    monkeypatch.setitem(_REGISTRY, "fine", Fine)
    _run("urls", "fine", "--interval", "0")
    assert capsys.readouterr().out.splitlines()[-1] == "All 1 download links answer"
