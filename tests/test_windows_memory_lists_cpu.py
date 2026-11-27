"""The Windows memory-list snapshot is read-only and reports unavailable data as None (CPU only)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.helpers.windows_memory_lists import windows_memory_lists  # noqa: E402


def test_snapshot_shape_or_unavailable():
    snapshot = windows_memory_lists()
    if sys.platform != "win32":
        assert snapshot is None
        return
    assert snapshot is not None, "the query needs no elevation on Windows"
    assert snapshot["unit"] == "GiB" and len(snapshot["standby_by_priority"]) == 8
    assert abs(snapshot["standby_total"] - sum(snapshot["standby_by_priority"])) < 1e-9
    assert all(value >= 0 for value in snapshot["standby_by_priority"] + [snapshot["free_and_zero"]])


def test_snapshot_is_none_off_windows(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    assert windows_memory_lists() is None
