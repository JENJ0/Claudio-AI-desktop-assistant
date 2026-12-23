"""Who keeps the disk and the processor busy while the models load. Reads Windows' own counters,
without administrator rights.
shortcut: here to find what holds back the reading of Whisper's model at the first start after
the PC is switched on (23/12/2026), out together with `logging_setup.loading_trace`."""

from __future__ import annotations

import ctypes
import struct
import time
from heapq import nlargest
from typing import Any, NamedTuple, cast

IOCTL_DISK_PERFORMANCE = 0x70020
SYSTEM_PROCESS_INFORMATION = 5
TOO_SMALL = 0xC0000004  # STATUS_INFO_LENGTH_MISMATCH
DEFENDER = "MsMpEng.exe"
MB, TICKS_S = 2**20, 10**7


class Used(NamedTuple):
    name: str
    read: int  # bytes, from the file cache too; not the files mapped in memory
    written: int
    cpu: int  # 100 ns


def processes() -> dict[int, Used]:
    """Every process in one call of 2-5 ms: psutil asks for one at a time, 0.6 s in all."""
    size = ctypes.c_ulong(2**20)
    while True:
        buffer = ctypes.create_string_buffer(size.value)
        status = ctypes.windll.ntdll.NtQuerySystemInformation(
            SYSTEM_PROCESS_INFORMATION, buffer, size, ctypes.byref(size)
        )
        if status & 0xFFFFFFFF != TOO_SMALL:
            break
        size.value += 2**16  # new ones may start in the meantime
    if status:
        raise OSError(f"NtQuerySystemInformation: {status & 0xFFFFFFFF:#x}")
    found, at = {}, 0
    while True:
        # SYSTEM_PROCESS_INFORMATION, 64 bit
        user, kernel, length, text = struct.unpack_from("<qqH6xQ", buffer, at + 40)
        (pid,) = struct.unpack_from("<Q", buffer, at + 80)
        read, written = struct.unpack_from("<qq", buffer, at + 232)
        if pid:  # 0 is the idle time
            name = ctypes.wstring_at(text, length // 2) if text else "?"
            found[pid] = Used(name, read, written, user + kernel)
        (following,) = struct.unpack_from("<L", buffer, at)
        if not following:
            return found
        at += following


def disk() -> tuple[int, int, int, int, int]:
    """Bytes read, bytes written, time spent reading, idle time (100 ns) and number of reads of
    the disk of C:, for everybody."""
    import win32file

    share = win32file.FILE_SHARE_READ | win32file.FILE_SHARE_WRITE
    handle = win32file.CreateFile(r"\\.\C:", 0, share, None, win32file.OPEN_EXISTING, 0, None)
    try:
        counters = win32file.DeviceIoControl(cast(Any, handle), IOCTL_DISK_PERFORMANCE, None, 88)
    finally:
        handle.Close()
    read, written, reading, _, idle, reads = struct.unpack_from("<5qL", counters)
    return read, written, reading, idle, reads


class DiskWatch:
    def __init__(self) -> None:
        self._before: tuple[float, tuple[int, ...], dict[int, Used]] | None = None

    def look(self) -> str:
        """What happened since the look before, on one line; nothing the first time. Busy means
        at least one request at a time, not a disk that can do no more: few reads, or long ones,
        say who is slow. A process that ends between two looks is not named."""
        disk_now = disk()  # first: its import, once, is not time the disk was busy
        now, used_now = time.perf_counter(), processes()
        before, self._before = self._before, (now, disk_now, used_now)
        if before is None:
            return ""
        then, disk_then, used_then = before
        read, written, reading, idle, reads = (
            b - a for a, b in zip(disk_then, disk_now, strict=True)
        )
        busy = 100 * (1 - idle / TICKS_S / (now - then))
        did = {}
        for pid, used in used_now.items():
            old = used_then.get(pid)
            if old is None or old.name != used.name:
                old = Used(used.name, 0, 0, 0)
            did[pid] = Used(
                used.name, used.read - old.read, used.written - old.written, used.cpu - old.cpu
            )
        shown = nlargest(4, did, key=lambda pid: did[pid].read + did[pid].written)
        shown += nlargest(2, did, key=lambda pid: did[pid].cpu)
        shown += [pid for pid in did if did[pid].name == DEFENDER]
        who = ", ".join(
            f"{did[pid].name} {pid}: read {did[pid].read / MB:.0f} MB, "
            f"written {did[pid].written / MB:.0f} MB, cpu {did[pid].cpu / TICKS_S:.1f} s"
            for pid in dict.fromkeys(shown)
        )
        each_ms = 1000 * reading / TICKS_S / max(reads, 1)
        disk_did = f"disk read {read / MB:.0f} MB ({reads} of {each_ms:.1f} ms), "
        disk_did += f"written {written / MB:.0f} MB"
        return f"{disk_did}, busy {min(max(busy, 0), 100):.0f}%; {who}"
