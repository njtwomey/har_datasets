from __future__ import annotations


def test_subset(windows):
    sub = windows[windows.y == "walking"]
    assert set(sub.y) == {"walking"}
    assert sub.channels == windows.channels
