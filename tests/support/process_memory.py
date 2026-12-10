"""
A test process's memory (I-27): returning it between tests, and how many test processes a Windows
machine's commit charge holds at once.

`drop_compiled_programs` is what tests/conftest.py runs after each module and
tests/test_ore_parity_sweep.py after each test. JAX keeps every program it compiles for the
process's lifetime, so a process grows with each test that compiles new ones; `jax.clear_caches()`
drops them (the next test compiles what it needs again, or reads it back from the persistent
cache). On Linux that alone does not shrink the process: glibc keeps freed memory in its
per-thread arenas (XLA compiles on many threads), so a process holds its high-water mark;
`malloc_trim(0)` returns the freed pages to the OS. Windows' allocator returns them by itself.

`processes_the_commit_charge_holds` caps the test processes started at once on Windows, for
`pytest -n auto` (tests/conftest.py) and the suite runner's `--jobs` (benchmarks/test_suite.py).
Windows does not overcommit: an allocation that crosses the commit limit aborts the process with
no message (2026-10-28: eight of 24 xdist processes, the commit charge at 118.9 GB of 121.3).
Linux overcommits.
"""
import ctypes
import gc
import sys

#: The commit charge one test process is allowed for on Windows: the largest of 24 under `-n auto`
#: reached 4.4 GB, their mean about 3 (2026-10-28).
COMMIT_PER_TEST_PROCESS = 4 << 30


def drop_compiled_programs():
    """Drop this process's compiled programs and return the memory they held to the OS."""
    import jax
    jax.clear_caches()
    gc.collect()
    return_freed_memory_to_the_os()


def return_freed_memory_to_the_os():
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except (OSError, AttributeError):  # not glibc (musl, ...): nothing to trim
            pass


class _MemoryStatus(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
        (name, ctypes.c_ulonglong) for name in ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile",
                                                "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual")]


def free_commit_bytes():
    """The commit charge still free on Windows (`GlobalMemoryStatusEx`), or None."""
    status = _MemoryStatus(dwLength=ctypes.sizeof(_MemoryStatus))
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return status.ullAvailPageFile


def processes_the_commit_charge_holds(count: int) -> int:
    """`count`, on Windows at most the free commit charge over `COMMIT_PER_TEST_PROCESS` (and at
    least 1)."""
    if sys.platform != "win32":
        return count
    free = free_commit_bytes()
    return count if free is None else max(1, min(count, free // COMMIT_PER_TEST_PROCESS))
