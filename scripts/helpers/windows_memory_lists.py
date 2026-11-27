"""Read-only snapshot of the Windows physical-memory lists (model-agnostic instrumentation).

Windows keeps file pages that no process maps any more on the standby list, which counts as available memory and
is repurposed oldest first when a process needs pages. A snapshot shows how much file cache a phase left behind and,
through the repurposed counters, how much of it later phases took back. It only reads
`NtQuerySystemInformation(SystemMemoryListInformation)`, which needs no elevation; it never purges or changes any
memory policy. On other platforms, or if the query fails, it returns `None`, which means unavailable, not zero.
"""

from __future__ import annotations

import ctypes
import sys

_SYSTEM_MEMORY_LIST_INFORMATION = 80
_PAGE_BYTES = 4096


class _MemoryListInformation(ctypes.Structure):
    _fields_ = [
        ("ZeroPageCount", ctypes.c_size_t),
        ("FreePageCount", ctypes.c_size_t),
        ("ModifiedPageCount", ctypes.c_size_t),
        ("ModifiedNoWritePageCount", ctypes.c_size_t),
        ("BadPageCount", ctypes.c_size_t),
        ("PageCountByPriority", ctypes.c_size_t * 8),
        ("RepurposedPagesByPriority", ctypes.c_size_t * 8),
        ("ModifiedPageCountPageFile", ctypes.c_size_t),
    ]


def windows_memory_lists() -> dict | None:
    """Standby (by priority), free and modified lists in GiB, plus cumulative repurposed standby pages in GiB."""
    if sys.platform != "win32":
        return None
    from ctypes import wintypes

    info = _MemoryListInformation()
    returned = wintypes.ULONG()
    status = ctypes.windll.ntdll.NtQuerySystemInformation(
        _SYSTEM_MEMORY_LIST_INFORMATION, ctypes.byref(info), ctypes.sizeof(info), ctypes.byref(returned))
    if status != 0:
        return None

    def gib(pages: int) -> float:
        return pages * _PAGE_BYTES / 2**30

    standby = [gib(pages) for pages in info.PageCountByPriority]
    repurposed = [gib(pages) for pages in info.RepurposedPagesByPriority]
    return {
        "unit": "GiB",
        "standby_total": sum(standby),
        "standby_by_priority": standby,
        "free_and_zero": gib(info.FreePageCount + info.ZeroPageCount),
        "modified": gib(info.ModifiedPageCount),
        "repurposed_standby_total_cumulative": sum(repurposed),
        "repurposed_standby_by_priority_cumulative": repurposed,
    }
