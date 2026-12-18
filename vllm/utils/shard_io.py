# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Random row reads into checkpoint shard files, on POSIX and on Windows.

`Qwen4ExpPLEDiskOffloadEmbedding` keeps the PLE table in the checkpoint files and
reads single rows out of them on every step. Doing that needs four services that
have no portable spelling:

  * locate the file and offset behind a pointer the weight loader handed over as
    an mmap view (`/proc/self/maps`);
  * hint the kernel that page runs are about to be read (`posix_fadvise`);
  * read one row at a given offset (`preadv`);
  * name the file behind an open handle, for error messages (`readlink`).

This module provides them as `mapped_file_of()` and `ShardReader`, so the model
code stays free of platform branches and the NVIDIA and XPU copies of the layer
can share one implementation.

The two backends do not read the same way, on purpose:

  * POSIX reads with `preadv` into the destination row, as before.
  * Windows maps the file read-only and copies out of the view. There is no
    `preadv` on Windows, and a mapped read-only page is system cache: it stays
    evictable and is never charged to the process commit, which is the whole
    point of offloading a 19 GiB table to disk. `PrefetchVirtualMemory`
    then plays exactly the role of `posix_fadvise(WILLNEED)`, and reading a row
    becomes a memory copy with no per-row system call.

`warm()` reads given byte runs of a shard file once, in file order, and drops
the data. It exists for the first steps after load: with a cold cache every row
costs a random page read from the disk, while one sequential pass fills the
cache at the disk's sequential bandwidth. The pages it leaves behind are
ordinary file cache, evictable like the mapped pages above.

`willneed_runs()` takes every run of one step in a single call because the PLE
access pattern is close to one row per page: `PrefetchVirtualMemory` accepts an
array of ranges, and queueing them one at a time would cost one system call per
row, which is what this path exists to avoid.

Note for the Windows backend: the file offset of a view is derived from
`ptr - AllocationBase`, which assumes the view starts at offset 0 of the file.
That holds for the `mmap(fd, 0)` safetensors uses, but it is an assumption, so
`verify_offset()` checks it against the file's own header at bind time rather
than letting a wrong offset surface as silently wrong rows.
"""

from __future__ import annotations

import json
import mmap
import os
from collections.abc import Sequence

PAGE_SIZE = mmap.PAGESIZE

__all__ = [
    "PAGE_SIZE",
    "ShardReader",
    "mapped_file_of",
    "open_shard",
    "verify_offset",
]


def verify_offset(path: str, file_offset: int, nbytes: int) -> str:
    """Name the safetensors tensor that is exactly [file_offset, +nbytes).

    A checkpoint shard handed to the loader is one whole tensor of its file, so
    a derived offset is only right when it lands on that tensor's first byte and
    spans all of it. Merely falling *inside* some tensor is not enough: the
    tensors cover nearly the whole file, so a shifted view would still land in
    one and the rows would be wrong in silence.

    Returns "" when `path` is not a readable safetensors file, so that a backend
    which derives the offset exactly is never blocked by this check.
    """
    try:
        with open(path, "rb") as handle:
            header_size = int.from_bytes(handle.read(8), "little")
            if not 0 < header_size <= 100_000_000:
                return ""
            header = json.loads(handle.read(header_size))
    except (OSError, ValueError):
        return ""
    data_start = 8 + header_size
    for name, meta in header.items():
        if name == "__metadata__" or not isinstance(meta, dict):
            continue
        offsets = meta.get("data_offsets")
        if not offsets:
            continue
        low, high = (data_start + bound for bound in offsets)
        if low == file_offset and high == file_offset + nbytes:
            return name
    raise ValueError(
        f"offset {file_offset} (+{nbytes} bytes) is no whole tensor of "
        f"{os.path.basename(path)}; the mapped view does not start at file offset 0"
    )


def _read_through(
    path: str, runs: Sequence[tuple[int, int]], chunk: int = 16 << 20
) -> int:
    """Read the byte runs [offset, +length) of `path` once and drop the data.

    Overlapping and adjacent runs are merged and read in file order, so each
    byte is read once and the disk sees sequential reads. Stops at end of file.
    Returns the number of bytes read.
    """
    merged: list[list[int]] = []
    for offset, length in sorted((int(o), int(n)) for o, n in runs):
        if length <= 0:
            continue
        if merged and offset <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], offset + length)
        else:
            merged.append([offset, offset + length])
    buffer = memoryview(bytearray(chunk))
    total = 0
    with open(path, "rb", buffering=0) as handle:
        for low, high in merged:
            handle.seek(low)
            while low < high:
                read = handle.readinto(buffer[: min(chunk, high - low)])
                if not read:
                    return total
                low += read
                total += read
    return total


if os.name != "nt":

    def mapped_file_of(ptr: int) -> tuple[str, int]:
        """Return the path and file offset of `ptr` from `/proc/self/maps`."""
        with open("/proc/self/maps") as maps:
            for line in maps:
                fields = line.split(maxsplit=5)
                low, high = (int(bound, 16) for bound in fields[0].split("-"))
                if low <= ptr < high:
                    path = fields[5].rstrip("\n") if len(fields) > 5 else ""
                    return path, ptr - low + int(fields[2], 16)
        return "", 0

    class ShardReader:
        """An open checkpoint shard file, read with `preadv`."""

        def __init__(self, path: str) -> None:
            self.path = path
            self.size = os.path.getsize(path)
            self._fd = os.open(path, os.O_RDONLY)

        def willneed_runs(self, runs: Sequence[tuple[int, int]]) -> bool:
            """Queue page runs [offset, +length) for reading."""
            for offset, length in runs:
                os.posix_fadvise(
                    self._fd, offset, length, os.POSIX_FADV_WILLNEED
                )
            return True

        def warm(self, runs: Sequence[tuple[int, int]]) -> int:
            """Read byte runs once to fill the page cache. Returns bytes read."""
            return _read_through(self.path, runs)

        def pread_into(self, out, offset: int) -> int:
            """Read len(out) bytes at `offset` into `out`. Returns bytes read."""
            return os.preadv(self._fd, [out], offset)

        def close(self) -> None:
            os.close(self._fd)

else:
    import ctypes
    import string
    from ctypes import wintypes

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _psapi = ctypes.WinDLL("psapi", use_last_error=True)

    class _MEMORY_BASIC_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BaseAddress", ctypes.c_void_p),
            ("AllocationBase", ctypes.c_void_p),
            ("AllocationProtect", wintypes.DWORD),
            ("PartitionId", wintypes.WORD),
            ("RegionSize", ctypes.c_size_t),
            ("State", wintypes.DWORD),
            ("Protect", wintypes.DWORD),
            ("Type", wintypes.DWORD),
        ]

    _kernel32.VirtualQuery.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_MEMORY_BASIC_INFORMATION),
        ctypes.c_size_t,
    ]
    _kernel32.VirtualQuery.restype = ctypes.c_size_t
    _kernel32.QueryDosDeviceW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.LPWSTR,
        wintypes.DWORD,
    ]
    _kernel32.QueryDosDeviceW.restype = wintypes.DWORD
    _kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    _psapi.GetMappedFileNameW.argtypes = [
        wintypes.HANDLE,
        ctypes.c_void_p,
        wintypes.LPWSTR,
        wintypes.DWORD,
    ]
    _psapi.GetMappedFileNameW.restype = wintypes.DWORD
    # PrefetchVirtualMemory is Windows 8 / Server 2012 and later. When it is
    # missing, willneed_runs() reports False and reads stay correct, only slower.
    _prefetch = getattr(_kernel32, "PrefetchVirtualMemory", None)
    if _prefetch is not None:
        _prefetch.argtypes = [
            wintypes.HANDLE,
            ctypes.c_size_t,
            ctypes.c_void_p,
            wintypes.ULONG,
        ]
        _prefetch.restype = wintypes.BOOL

    _dos_devices: dict[str, str] | None = None

    def _devices() -> dict[str, str]:
        r"""Map \Device\HarddiskVolumeN to its drive letter. Built once."""
        global _dos_devices
        if _dos_devices is None:
            table, buf = {}, ctypes.create_unicode_buffer(1024)
            for letter in string.ascii_uppercase:
                if _kernel32.QueryDosDeviceW(f"{letter}:", buf, 1024):
                    table[buf.value] = f"{letter}:"
            _dos_devices = table
        return _dos_devices

    def mapped_file_of(ptr: int) -> tuple[str, int]:
        """Return the path and file offset of `ptr`, or ("", 0) if not mapped."""
        buf = ctypes.create_unicode_buffer(32768)
        if not _psapi.GetMappedFileNameW(
            _kernel32.GetCurrentProcess(), ctypes.c_void_p(ptr), buf, 32768
        ):
            return "", 0
        nt_path = buf.value
        path = nt_path
        for device, letter in _devices().items():
            if nt_path.startswith(device + "\\"):
                path = letter + nt_path[len(device) :]
                break
        info = _MEMORY_BASIC_INFORMATION()
        if not _kernel32.VirtualQuery(
            ctypes.c_void_p(ptr), ctypes.byref(info), ctypes.sizeof(info)
        ):
            raise OSError(ctypes.get_last_error(), "VirtualQuery failed")
        return path, ptr - int(info.AllocationBase or 0)

    class ShardReader:
        """An open checkpoint shard file, mapped read-only and copied out of."""

        def __init__(self, path: str) -> None:
            self.path = path
            self.size = os.path.getsize(path)
            self._handle = open(path, "rb")
            self._map = mmap.mmap(self._handle.fileno(), 0, access=mmap.ACCESS_READ)
            self._view = memoryview(self._map)
            # Base address of the view, for PrefetchVirtualMemory.
            # ctypes.c_char.from_buffer refuses an ACCESS_READ mmap ("underlying
            # buffer is not writable"), so take the address through numpy and
            # drop that view at once: any live exported view would make close()
            # fail with BufferError.
            import numpy as np

            array = np.frombuffer(self._map, dtype=np.uint8)
            self._base = array.__array_interface__["data"][0]
            del array

        def willneed_runs(self, runs: Sequence[tuple[int, int]]) -> bool:
            """Queue page runs [offset, +length) in one PrefetchVirtualMemory.

            Returns False when the hint was not taken; reads stay correct.
            """
            if _prefetch is None or len(runs) == 0:
                return False
            import numpy as np

            # Checked as signed: a negative offset or length is a caller bug,
            # and it would be invisible once the values are unsigned.
            ranges = np.asarray(runs, dtype=np.int64).reshape(-1, 2)
            if ranges.min() < 0 or ranges[:, 0].max() >= self.size:
                raise ValueError(f"range outside {self.path} ({self.size} bytes)")
            # A page run that covers the last row of a file runs past its end,
            # because the file does not end on a page boundary. posix_fadvise
            # ignores that tail; here it has to be clipped.
            np.minimum(ranges[:, 1], self.size - ranges[:, 0], out=ranges[:, 1])
            # WIN32_MEMORY_RANGE_ENTRY is {void *, SIZE_T}: two 64-bit words on
            # x64, so the array is already the array of structures Windows wants.
            ranges = ranges.astype(np.uint64)
            ranges[:, 0] += self._base
            return bool(
                _prefetch(
                    _kernel32.GetCurrentProcess(),
                    len(ranges),
                    ctypes.c_void_p(ranges.ctypes.data),
                    0,
                )
            )

        def warm(self, runs: Sequence[tuple[int, int]]) -> int:
            """Read byte runs once to fill the file cache. Returns bytes read.

            Reads through a separate unbuffered handle in large blocks rather
            than faulting the view in page by page.
            """
            return _read_through(self.path, runs)

        def pread_into(self, out, offset: int) -> int:
            """Read len(out) bytes at `offset` into `out`. Returns bytes read."""
            destination = memoryview(out).cast("B")
            nbytes = len(destination)
            if offset < 0 or offset >= self.size:
                return 0
            read = min(nbytes, self.size - offset)
            destination[:read] = self._view[offset : offset + read]
            return read

        def close(self) -> None:
            self._view.release()
            self._map.close()
            self._handle.close()


def open_shard(path: str) -> ShardReader:
    """Open a checkpoint shard file for row reads."""
    return ShardReader(path)
