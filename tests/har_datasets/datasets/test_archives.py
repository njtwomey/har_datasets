from __future__ import annotations

import io
import os
import zipfile
from pathlib import Path

from har_datasets.datasets.archives import extract_nested


def zip_bytes(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, content in members.items():
            z.writestr(name, content)
    return buf.getvalue()


def test_extract_nested_deletes_inner_archives_at_every_depth(tmp_path):
    inner = zip_bytes({"deep/a.csv": b"1"})
    (tmp_path / "outer.zip").write_bytes(zip_bytes({"inner.zip": inner, "b.csv": b"2"}))
    extract_nested(tmp_path)
    files = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file())
    assert files == ["b.csv", "deep/a.csv"]


def test_extract_nested_never_deletes_a_download(tmp_path):
    download = tmp_path / "raw" / "d.zip"
    download.parent.mkdir()
    download.write_bytes(zip_bytes({"a.csv": b"1"}))
    root = tmp_path / "extracted"
    root.mkdir()
    os.link(download, root / "d.zip")  # a download hard-linked into the extraction
    extract_nested(root, keep=[download])
    assert (root / "a.csv").read_bytes() == b"1"
    assert download.exists() and (root / "d.zip").exists(), "extracted, but not deleted"
    assert Path(root / "d.zip").stat().st_ino == download.stat().st_ino
