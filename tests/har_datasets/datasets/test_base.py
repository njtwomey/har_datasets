from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import textwrap
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pooch
import pytest
from tests.conftest import SYNTH_INFO, MultiTaskBuilder, SyntheticBuilder

import har_datasets as hd
from har_datasets import DatasetBuilder, DatasetInfo, RawSession, RemoteFile
from har_datasets.core.info import imu
from har_datasets.datasets import base

# ---------------------------------------------------------------------------------------------- build() validation


def test_builder_rejects_bad_data(home):
    class Bad(SyntheticBuilder):
        def generate_sessions(self, root):
            yield hd.RawSession(subject="0", data=np.full((10, 9), np.nan), labels=["1"] * 10)

    with pytest.raises(ValueError, match="non-finite"):
        Bad(home=home).build()

    class UnknownLabel(SyntheticBuilder):
        def generate_sessions(self, root):
            yield hd.RawSession(subject="0", data=np.zeros((10, 9)), labels=["7"] * 10)

    with pytest.raises(KeyError, match="native labels"):
        UnknownLabel(home=home).build()


def test_builder_encodes_tasks(home):
    def session(**tasks):
        return hd.RawSession(subject="0", data=np.zeros((10, 9)), labels=["1"] * 10, tasks=tasks)

    class Undeclared(SyntheticBuilder):
        def generate_sessions(self, root):
            yield session(location=["h"] * 10)

    with pytest.raises(KeyError, match=r"not declared in info\.tasks"):
        Undeclared(home=home).build()

    class UnknownRoom(MultiTaskBuilder):
        def generate_sessions(self, root):
            yield session(location=["x"] * 10)

    with pytest.raises(KeyError, match="native location labels"):
        UnknownRoom(home=home).build()

    class WrongLength(MultiTaskBuilder):
        def generate_sessions(self, root):
            yield session(location=["h"] * 5)

    with pytest.raises(ValueError, match="location labels"):
        WrongLength(home=home).build()

    class NoRooms(MultiTaskBuilder):
        def generate_sessions(self, root):
            yield session()

    ds = NoRooms(home=home).build(strict=False)
    assert ds.tasks == {"location": ("hall", "kitchen", "lounge")}
    assert (ds.sessions[0].tasks["location"] == -1).all()


class OneSubject(SyntheticBuilder):
    """The synthetic builder's info (4 subjects, a split holding out subject 3), but data of subject 0 only."""

    def generate_sessions(self, root):
        for raw in super().generate_sessions(root):
            if raw.subject == "0":
                yield raw


def test_build_refuses_data_that_does_not_match_the_info(home):
    with pytest.raises(ValueError, match="info says 4 subjects, the data has 1") as err:
        OneSubject(home=home).build()
    assert "split 'default' names subjects the data does not have: ['3']" in str(err.value)
    with pytest.raises(ValueError, match="info says 4 subjects"):
        OneSubject(home=home).prepare()
    assert not OneSubject(home=home).processed_dir.exists()  # nothing inconsistent was cached
    # the escape hatch builds it anyway
    ds = OneSubject(home=home).build(strict=False)
    assert ds.subjects == ["0"]


def test_build_checks_split_subjects_exist(home):
    class BadSplit(SyntheticBuilder):
        info = SYNTH_INFO.model_copy(update={"splits": {"default": ("3", "99")}})

    with pytest.raises(ValueError, match=r"split 'default' names subjects the data does not have: \['99'\]"):
        BadSplit(home=home).build()


def test_build_checks_sample_times_against_fs(home):
    n = 100
    period = 1 / SYNTH_INFO.fs

    def builder(t):
        class Timed(SyntheticBuilder):
            def generate_sessions(self, root):
                for raw in super().generate_sessions(root):
                    yield RawSession(raw.subject, raw.data[:n], raw.labels[:n], raw.meta, t=t)

        return Timed(home=home)

    assert builder(0.5 + np.arange(n) * period).build().n_samples == 8 * n
    jitter = np.random.default_rng(0).uniform(-0.2, 0.2, n) * period  # quantised clocks still pass
    assert builder(np.arange(n) * period + jitter).build().n_samples == 8 * n
    with pytest.raises(ValueError, match="not sampled at 50 Hz"):
        builder(np.arange(n) / 100.0).build()  # a file recorded at 100 Hz
    gap = np.arange(n) * period
    gap[60:] += 1.0
    with pytest.raises(ValueError, match="not sampled at 50 Hz"):
        builder(gap).build()
    with pytest.raises(ValueError, match="not sampled at 50 Hz"):
        builder(np.arange(n)[::-1] * period).build()
    with pytest.raises(ValueError, match=r"t \(99,\)"):
        builder(np.arange(n - 1) * period).build()


@pytest.mark.parametrize(
    "labels",
    [
        np.array([3, 1, 1, 2, 3, 0]),
        np.array([3.0, 1.0, 2.0, 1.0]),
        np.array(["b", "a", "b", "c"]),
        ["b", "a", "b", "c"],
        np.array(["b", "a", "c"], dtype=object),
        np.array([], dtype=np.int64),
    ],
)
def test_encode_gives_the_codes_of_the_labels_string_form(home, labels):
    native = np.asarray(labels)
    keys = sorted(set(native.astype(str).tolist()))
    code_of = {k: i - 1 for i, k in enumerate(keys)}  # the first key is unlabelled
    codes = SyntheticBuilder(home=home)._encode(labels, code_of, len(native), "labels", "info.labels")
    assert codes.dtype == np.int16
    np.testing.assert_array_equal(codes, [code_of[str(v)] for v in native.astype(str)])
    with pytest.raises(KeyError, match=r"native labels \['4'\] missing from info.labels"):
        SyntheticBuilder(home=home)._encode([1, 4], {"1": 0}, 2, "labels", "info.labels")


@pytest.mark.parametrize("missing", [None, np.nan, pd.NA], ids=["None", "nan", "NA"])
def test_missing_labels_read_nan_whatever_pandas_made_of_them(home, missing):
    labels = np.array(["walk", missing, "walk"], dtype=object)
    codes = SyntheticBuilder(home=home)._encode(labels, {"walk": 0, "nan": -1}, 3, "labels", "info.labels")
    np.testing.assert_array_equal(codes, [0, -1, 0])


# ---------------------------------------------------------------------------------------------- the processed copy


def counting(cls, info=None):
    """A subclass of ``cls`` (with ``info``, if given) that counts its conversions in ``calls``."""

    class Counting(cls):
        calls = 0

        def generate_sessions(self, root):
            type(self).calls += 1
            yield from super().generate_sessions(root)

    if info is not None:
        Counting.info = info
    return Counting


def test_processed_copy_is_rebuilt_when_semantic_info_changes(home):
    first = counting(SyntheticBuilder)
    ds = first(home=home).prepare()
    assert first.calls == 1 and first(home=home).is_prepared()
    assert first(home=home).prepare().fingerprint == ds.fingerprint and first.calls == 1  # loaded, not converted

    relabelled = counting(
        SyntheticBuilder, SYNTH_INFO.model_copy(update={"labels": {**SYNTH_INFO.labels, "1": "jumping"}})
    )
    assert not relabelled(home=home).is_prepared()
    ds2 = relabelled(home=home).prepare()
    assert relabelled.calls == 1 and "jumping" in ds2.classes and "walking" not in ds2.classes
    assert ds2.fingerprint != ds.fingerprint

    split = counting(SyntheticBuilder, relabelled.info.model_copy(update={"splits": {"default": ("2",)}}))
    ds3 = split(home=home).prepare()
    assert split.calls == 1 and ds3.splits == {"default": ("2",)} and ds3.fingerprint != ds2.fingerprint

    tasks = {"location": {"h": "hall", "l": "lounge", "k": "kitchen", "-": None}}
    tasked = counting(SyntheticBuilder, split.info.model_copy(update={"tasks": tasks}))
    ds4 = tasked(home=home).prepare()
    assert tasked.calls == 1 and ds4.tasks == {"location": ("hall", "kitchen", "lounge")}

    # a descriptive change needs no conversion, but the loaded dataset carries the builder's current info
    described = counting(SyntheticBuilder, tasked.info.model_copy(update={"notes": "new notes", "title": "New"}))
    ds5 = described(home=home).prepare()
    assert described.calls == 0 and ds5.info == described.info and ds5.info.notes == "new notes"
    assert ds5.fingerprint == ds4.fingerprint

    # a new builder version is a new processed copy
    bumped = counting(SyntheticBuilder, described.info)
    bumped.version = "2"
    assert bumped(home=home).prepare().fingerprint != ds5.fingerprint and bumped.calls == 1


def test_fingerprint_covers_the_kind_of_registered_modalities(home, monkeypatch):
    from dataclasses import replace as replace_modality

    from har_datasets.core import vocabulary
    from har_datasets.core.info import ChannelSpec

    monkeypatch.setattr(vocabulary, "_REGISTERED", dict(vocabulary._REGISTERED))  # unregistered after the test
    vocabulary.register_modality("probe_motion", "1", kind="scalar")
    channel = ChannelSpec(placement="wrist", modality="probe_motion", axis="value", unit="1")
    probe = counting(SyntheticBuilder, SYNTH_INFO.model_copy(update={"channels": (*SYNTH_INFO.channels, channel)}))
    before = probe(home=home).fingerprint
    monkeypatch.setitem(vocabulary._REGISTERED, "probe_motion",
                        replace_modality(vocabulary._REGISTERED["probe_motion"], kind="binary"))  # fmt: skip
    assert probe(home=home).fingerprint != before
    assert SyntheticBuilder(home=home).fingerprint == counting(SyntheticBuilder)(home=home).fingerprint


def test_processed_copies_of_earlier_versions_still_load(home):
    ds = SyntheticBuilder(home=home).prepare()
    path = SyntheticBuilder(home=home).processed_dir / "dataset.json"
    meta = json.loads(path.read_text())
    meta["fingerprint"] = "an-old-style-fingerprint"
    meta["info"]["notes"] = "stale notes"
    path.write_text(json.dumps(meta))
    builder = counting(SyntheticBuilder)
    again = builder(home=home).prepare()
    assert builder.calls == 0 and again.fingerprint == ds.fingerprint and again.info == SYNTH_INFO


def test_unreadable_processed_copy_is_rebuilt(home):
    SyntheticBuilder(home=home).prepare()
    (SyntheticBuilder(home=home).processed_dir / "dataset.json").write_text("{not json")
    builder = counting(SyntheticBuilder)
    assert not builder(home=home).is_prepared()
    assert builder(home=home).prepare().n_samples > 0 and builder.calls == 1


def test_failed_build_or_save_leaves_no_processed_copy(home, monkeypatch):
    class Broken(SyntheticBuilder):
        def generate_sessions(self, root):
            yield from list(super().generate_sessions(root))[:2]
            raise OSError("disk read error")

    with pytest.raises(OSError, match="disk read error"):
        Broken(home=home).prepare()
    target = SyntheticBuilder(home=home).processed_dir
    assert not target.exists()

    def half_save(self, directory):
        (Path(directory) / "data.parquet").write_text("partial")
        raise OSError("disk full")

    monkeypatch.setattr(hd.HARDataset, "save", half_save)
    with pytest.raises(OSError, match="disk full"):
        SyntheticBuilder(home=home).prepare()
    assert not target.exists() and not list(target.parent.glob(".tmp-*"))
    monkeypatch.undo()
    assert SyntheticBuilder(home=home).prepare().n_samples > 0


# ---------------------------------------------------------------------------------------------- download and extract


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_zip(path: Path, members: dict[str, bytes | str]) -> Path:
    with zipfile.ZipFile(path, "w") as z:
        for name, content in members.items():
            z.writestr(name, content)
    return path


def nested_zip(path: Path, inner: dict[str, str], outer: dict[str, str] | None = None) -> Path:
    """A zip holding ``outer`` files and ``data.zip``, which holds ``inner`` (as UCI publishes)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, content in inner.items():
            z.writestr(name, content)
    return make_zip(path, {**(outer or {}), "release/data.zip": buf.getvalue()})


@pytest.fixture
def remote(tmp_path, monkeypatch):
    """A fake web server for ``pooch.retrieve``: ``served`` maps a URL to a local file.

    Like pooch, it skips a file already present with the expected hash, refuses content with another hash and moves a
    download into place only once complete.
    """
    served: dict[str, Path] = {}
    calls: list[str] = []
    failures: dict[str, int] = {}

    def retrieve(url, known_hash, fname, path, progressbar=True, downloader=None):
        calls.append(url)
        dest = Path(path) / fname
        expected = known_hash.removeprefix("sha256:") if known_hash else None
        if dest.exists() and (expected is None or sha256(dest) == expected):
            return str(dest)
        if failures.get(url, 0) > 0:
            failures[url] -= 1
            raise ConnectionError(f"connection to {url} reset")
        if url not in served:
            raise ConnectionError(f"404 for {url}")
        if expected is not None and sha256(served[url]) != expected:
            raise ValueError(f"SHA256 hash of downloaded file ({fname}) does not match the known hash")
        Path(path).mkdir(parents=True, exist_ok=True)
        part = dest.with_name(fname + ".part")
        shutil.copy(served[url], part)
        part.replace(dest)
        return str(dest)

    monkeypatch.setattr(pooch, "retrieve", retrieve)
    monkeypatch.setattr(base, "RETRY_PAUSE", 0.0)
    src = tmp_path / "server"
    src.mkdir()
    return SimpleNamespace(served=served, calls=calls, failures=failures, dir=src)


def info_of(files, n_subjects, **update):
    fields = {
        "name": "probe",
        "title": "Probe",
        "authors": "Nobody",
        "year": 2026,
        "homepage": "https://example.org",
        "citation": "@misc{p}",
        "fs": 10.0,
        "n_subjects": n_subjects,
        "channels": tuple(imu("wrist", modalities=("acc",))),
        "labels": {"1": "walking"},
        "files": files,
    }
    return DatasetInfo(**{**fields, **update})


def remote_file(remote, path: Path, url: str | None = None, **kwargs) -> RemoteFile:
    url = url or f"https://example.org/{path.name}"
    remote.served[url] = path
    return RemoteFile(url=url, filename=path.name, sha256=sha256(path), **kwargs)


class CsvBuilder(DatasetBuilder):
    """One session per extracted CSV file, whose single line holds the three acceleration values."""

    def generate_sessions(self, root):
        for f in sorted(root.rglob("*.csv")):
            values = np.array([float(v) for v in f.read_text().strip().split(",")])
            yield RawSession(subject=f.stem, data=np.tile(values, (20, 1)), labels=["1"] * 20)


def csv_builder(files, n_subjects, **update):
    return type("Probe", (CsvBuilder,), {"info": info_of(files, n_subjects, **update)})


def test_download_extracts_nested_archives_and_links_plain_files(home, remote):
    archive = nested_zip(remote.dir / "d.zip", {"rec/s1.csv": "1,2,3", "rec/s2.csv": "4,5,6"}, {"readme.txt": "hi"})
    table = remote.dir / "s3.csv"
    table.write_text("7,8,9")
    files = (remote_file(remote, archive), remote_file(remote, table))
    builder = csv_builder(files, 3)(home=home)
    root = builder.download()
    assert root == builder.raw_dir / "extracted"
    found = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}
    assert found == {"release/rec/s1.csv", "release/rec/s2.csv", "readme.txt", "s3.csv", ".complete", ".inventory"}
    assert not list(root.rglob("*.zip")), "nested archives are deleted once extracted"
    assert (root / "s3.csv").stat().st_ino == (builder.raw_dir / "s3.csv").stat().st_ino, "hard link, not a copy"
    assert json.loads((root / ".complete").read_text()) == {f.filename: f.sha256 for f in files}
    assert not list(builder.raw_dir.glob(".tmp-*"))
    ds = builder.prepare()
    assert ds.subjects == ["s1", "s2", "s3"] and ds.sessions[2].data[0].tolist() == [7.0, 8.0, 9.0]


def test_download_extracts_again_when_a_file_changes(home, remote):
    a = make_zip(remote.dir / "d.zip", {"rec/s1.csv": "1,2,3"})
    builder = csv_builder((remote_file(remote, a),), 1)
    root = builder(home=home).download()
    assert (root / "rec" / "s1.csv").read_text() == "1,2,3"
    builder(home=home).download()  # unchanged: nothing is extracted again
    assert (root / "rec" / "s1.csv").read_text() == "1,2,3"

    new = remote.dir / "v2"
    new.mkdir()
    b = make_zip(new / "d.zip", {"rec/s1.csv": "9,9,9", "rec/s2.csv": "4,5,6"})
    ds = csv_builder((remote_file(remote, b, url="https://example.org/v2/d.zip"),), 2)(home=home).prepare()
    assert sha256(builder(home=home).raw_dir / "d.zip") == sha256(b)
    assert sorted(p.name for p in root.rglob("*.csv")) == ["s1.csv", "s2.csv"]
    assert (root / "rec" / "s1.csv").read_text() == "9,9,9"
    assert ds.subjects == ["s1", "s2"] and ds.sessions[0].data[0].tolist() == [9.0, 9.0, 9.0]


def test_inner_archives_are_dropped_and_extracted_again_when_needed(home, remote):
    tar = io.BytesIO()
    with tarfile.open(fileobj=tar, mode="w:gz") as t:
        body = b"10,11,12"
        member = tarfile.TarInfo("rec/s4.csv")
        member.size = len(body)
        t.addfile(member, io.BytesIO(body))
    inner = {"rec/s1.csv": "1,2,3", "rec/s2.csv": "4,5,6"}
    archive = nested_zip(remote.dir / "d.zip", inner, {"release/more.tar.gz": tar.getvalue()})
    table = remote.dir / "s3.csv"
    table.write_text("7,8,9")
    files = (remote_file(remote, archive), remote_file(remote, table))
    builder = csv_builder(files, 4)(home=home)
    assert builder.prepare().subjects == ["s1", "s2", "s3", "s4"]
    root = builder.raw_dir / "extracted"
    assert not [p for p in root.rglob("*") if p.suffix in {".zip", ".gz"}], "the inner archives are gone"
    assert sha256(builder.raw_dir / "d.zip") == files[0].sha256, "the download itself stays"
    assert sha256(builder.raw_dir / "s3.csv") == files[1].sha256
    assert set(json.loads((root / ".inventory").read_text())) == {
        "release/rec/s1.csv", "release/rec/s2.csv", "release/rec/s4.csv", "s3.csv",
    }  # fmt: skip

    (root / "release" / "rec" / "s4.csv").unlink()  # lost after its archive was deleted
    (root / "release" / "rec" / "s1.csv").write_text("1,2")  # changed
    ds = builder.prepare(force=True)  # extracts the downloads again, inner archives included
    assert ds.subjects == ["s1", "s2", "s3", "s4"] and ds.sessions[0].data[0].tolist() == [1.0, 2.0, 3.0]
    assert not list(root.rglob("*.zip"))

    shutil.rmtree(root)  # the whole extraction (e.g. to save space): prepare extracts it again
    assert builder.prepare(force=True).subjects == ["s1", "s2", "s3", "s4"]
    assert remote.calls.count(files[0].url) == 3, "from the download in place, never fetched again"


def test_download_adopts_an_extraction_from_before_manifests(home, remote):
    a = make_zip(remote.dir / "d.zip", {"rec/s1.csv": "1,2,3"})
    builder = csv_builder((remote_file(remote, a),), 1)(home=home)
    root = builder.download()
    # what earlier versions left: an empty marker, and nested archives with an ".extracted" marker
    (root / ".complete").write_text("")
    (root / "rec" / "inner.zip").write_bytes(a.read_bytes())
    (root / "rec" / "inner.zip.extracted").touch()
    (root / "rec" / "kept.csv").write_text("5,5,5")  # would vanish if the archives were extracted again
    os.link(builder.raw_dir / "d.zip", root / "d.zip")  # a download linked in, marked as extracted: kept
    (root / "d.zip.extracted").touch()
    builder.download()
    assert (root / "rec" / "kept.csv").exists()
    assert not (root / "rec" / "inner.zip").exists() and not (root / "rec" / "inner.zip.extracted").exists()
    assert (root / "d.zip").exists() and not (root / "d.zip.extracted").exists()
    assert sha256(builder.raw_dir / "d.zip") == sha256(a)
    assert json.loads((root / ".complete").read_text()) == {"d.zip": sha256(a)}

    # a marker older than the download (the file changed since) is not trusted
    (root / ".complete").write_text("")
    past = time.time() - 3600
    os.utime(root / ".complete", (past, past))
    builder.download()
    assert not (root / "rec" / "kept.csv").exists()


def test_download_retries_and_falls_back_to_mirrors(home, remote, monkeypatch):
    class MirroredFile(RemoteFile):  # RemoteFile.mirrors, where the core package provides it
        mirrors: tuple[str, ...] = ()

    a = make_zip(remote.dir / "d.zip", {"rec/s1.csv": "1,2,3"})
    remote.served["https://mirror.example.org/d.zip"] = a
    sleeps: list[float] = []
    monkeypatch.setattr(base.time, "sleep", sleeps.append)
    monkeypatch.setattr(base, "RETRY_PAUSE", 2.0)
    primary = "https://example.org/gone/d.zip"
    f = MirroredFile(url=primary, filename="d.zip", sha256=sha256(a), mirrors=("https://mirror.example.org/d.zip",))
    csv_builder((f,), 1)(home=home).download()
    assert remote.calls == [primary, "https://mirror.example.org/d.zip"] and sleeps == []

    # a transient failure is retried after a pause that doubles
    remote.calls.clear()
    (csv_builder((f,), 1)(home=home).raw_dir / "d.zip").unlink()
    remote.failures["https://mirror.example.org/d.zip"] = 1
    csv_builder((f,), 1)(home=home).download()
    assert remote.calls == [primary, f.mirrors[0], primary, f.mirrors[0]] and sleeps == [2.0]

    # a file that never arrives with the pinned hash is an error naming every URL
    bad = MirroredFile(url=primary, filename="e.zip", sha256="0" * 64, mirrors=("https://mirror.example.org/d.zip",))
    with pytest.raises(RuntimeError, match=r"could not download e\.zip from .*gone/d\.zip, .*mirror"):
        csv_builder((bad,), 1)(home=home).download()
    assert sleeps == [2.0, 2.0, 4.0]


def test_archives_cannot_write_outside_their_directory(home, remote, tmp_path):
    evil = make_zip(remote.dir / "evil.zip", {"../escaped.csv": "1,1,1", "/abs.csv": "2,2,2", "ok/s1.csv": "3,3,3"})
    builder = csv_builder((remote_file(remote, evil),), 3)(home=home)
    root = builder.download()
    assert not (builder.raw_dir / "escaped.csv").exists() and not Path("/abs.csv").exists()
    assert sorted(str(p.relative_to(root)) for p in root.rglob("*.csv")) == ["abs.csv", "escaped.csv", "ok/s1.csv"]

    tar = remote.dir / "evil.tar"
    with tarfile.open(tar, "w") as t:
        member = tarfile.TarInfo("../escaped_tar.csv")
        member.size = 5
        t.addfile(member, io.BytesIO(b"1,1,1"))
    builder = csv_builder((remote_file(remote, tar),), 1, name="probe_tar")(home=home)
    with pytest.raises(tarfile.OutsideDestinationError):
        builder.download()
    assert not (builder.raw_dir / "escaped_tar.csv").exists()
    assert not (builder.raw_dir / "extracted").exists() and not list(builder.raw_dir.glob(".tmp-*"))


# ---------------------------------------------------------------------------------------------- concurrency

RACE_SCRIPT = """
import os, shutil, sys, time
from pathlib import Path

import numpy as np
import pooch

from har_datasets import DatasetBuilder, DatasetInfo, RawSession, RemoteFile
from har_datasets.core.info import imu

work, sha, n = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])


def retrieve(url, known_hash, fname, path, progressbar=True, downloader=None):
    dest = Path(path) / fname
    Path(path).mkdir(parents=True, exist_ok=True)
    part = dest.with_name(f"{fname}.{os.getpid()}.part")
    shutil.copy(work / "src.zip", part)
    part.replace(dest)
    return str(dest)


pooch.retrieve = retrieve


class Race(DatasetBuilder):
    info = DatasetInfo(
        name="race", title="Race", authors="Nobody", year=2026, homepage="https://example.org", citation="@misc{r}",
        fs=10.0, n_subjects=n, channels=tuple(imu("wrist", modalities=("acc",))), labels={"1": "walking"},
        files=(RemoteFile(url="https://example.org/d.zip", filename="d.zip", sha256=sha),),
    )

    def generate_sessions(self, root):
        for f in sorted(root.rglob("*.csv")):
            values = np.array([float(v) for v in f.read_text().split(",")])
            yield RawSession(subject=f.stem, data=np.tile(values, (5, 1)), labels=["1"] * 5)


while not (work / "go").exists():
    time.sleep(0.005)
print(len(Race(home=work / "home").prepare().sessions))
"""


def test_two_processes_prepare_one_dataset(tmp_path):
    n = 1500
    src = make_zip(tmp_path / "src.zip", {f"rec/s{i:04d}.csv": "1.0,2.0,3.0" for i in range(n)})
    script = tmp_path / "race.py"
    script.write_text(textwrap.dedent(RACE_SCRIPT))
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(Path(hd.__file__).parents[1]), os.environ.get("PYTHONPATH", "")]),
    }
    procs = [
        subprocess.Popen(
            [sys.executable, str(script), str(tmp_path), sha256(src), str(n)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        for _ in range(2)
    ]
    time.sleep(1.0)  # let both import and wait at the start line
    (tmp_path / "go").touch()
    outputs = [p.communicate(timeout=300) for p in procs]
    for p, (out, err) in zip(procs, outputs, strict=True):
        assert p.returncode == 0, err[-2000:]
        assert out.split() == [str(n)]
    stored = hd.HARDataset.load(tmp_path / "home" / "catalogue" / "processed" / "race" / "v1")
    assert len(stored.sessions) == n
    raw = tmp_path / "home" / "catalogue" / "raw" / "race"
    assert len(list((raw / "extracted").rglob("*.csv"))) == n
    assert not list(raw.glob(".tmp-*")) and not list(raw.glob("*.part"))


def test_lock_is_reentrant_and_excludes_other_threads(tmp_path):
    import threading

    lock = tmp_path / "x.lock"
    order: list[str] = []
    with base._exclusive(lock, "waiting"):
        with base._exclusive(lock, "waiting"):  # the same thread may take it again
            order.append("nested")

        def other():
            with base._exclusive(lock, "waiting"):
                order.append("other")

        thread = threading.Thread(target=other)
        thread.start()
        time.sleep(0.2)
        order.append("first done")
    thread.join(5)
    assert order == ["nested", "first done", "other"]


def test_pandas_factorize_is_available():
    # _encode relies on factorize keeping NaN as a value of its own
    codes, uniques = pd.factorize(np.array([1.0, np.nan, 1.0]), use_na_sentinel=False)
    assert codes.tolist() == [0, 1, 0] and len(uniques) == 2
