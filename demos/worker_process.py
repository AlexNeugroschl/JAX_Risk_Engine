"""Windows job ownership for the Python benchmark workers and their descendants."""


class WindowsJob:
    """Create before suspended Popen, attach then resume, close after the worker ends.

    Nested jobs include descendants even when they create process groups of their own:
    https://learn.microsoft.com/en-us/windows/win32/procthread/job-objects
    No process is opened or terminated by a caller-supplied PID; `track` opens only the job's own
    processes, to read their memory.
    """
    def __init__(self):
        import ctypes as c
        from ctypes import wintypes as w

        class Basic(c.Structure):
            _fields_ = [("process_time", c.c_longlong), ("job_time", c.c_longlong),
                        ("flags", w.DWORD), ("min_working_set", c.c_size_t),
                        ("max_working_set", c.c_size_t), ("active_processes", w.DWORD),
                        ("affinity", c.c_size_t), ("priority", w.DWORD), ("scheduling", w.DWORD)]

        class Extended(c.Structure):
            _fields_ = [("basic", Basic), ("io", c.c_ulonglong * 6),
                        ("process_memory", c.c_size_t), ("job_memory", c.c_size_t),
                        ("peak_process_memory", c.c_size_t), ("peak_job_memory", c.c_size_t)]

        class ThreadEntry(c.Structure):
            _fields_ = [("size", w.DWORD), ("usage", w.DWORD), ("id", w.DWORD),
                        ("owner", w.DWORD), ("priority", w.LONG), ("delta", w.LONG), ("flags", w.DWORD)]

        self.api = c.WinDLL("kernel32", use_last_error=True)
        self.api.CreateJobObjectW.argtypes, self.api.CreateJobObjectW.restype = (w.LPVOID, w.LPCWSTR), w.HANDLE
        self.api.SetInformationJobObject.argtypes = (w.HANDLE, c.c_int, w.LPVOID, w.DWORD)
        self.api.SetInformationJobObject.restype = w.BOOL
        self.api.AssignProcessToJobObject.argtypes, self.api.AssignProcessToJobObject.restype = (w.HANDLE, w.HANDLE), w.BOOL
        self.api.CloseHandle.argtypes, self.api.CloseHandle.restype = (w.HANDLE,), w.BOOL
        self.api.CreateToolhelp32Snapshot.argtypes, self.api.CreateToolhelp32Snapshot.restype = (w.DWORD, w.DWORD), w.HANDLE
        for name in ("Thread32First", "Thread32Next"):
            function = getattr(self.api, name)
            function.argtypes, function.restype = (w.HANDLE, c.POINTER(ThreadEntry)), w.BOOL
        self.api.OpenThread.argtypes, self.api.OpenThread.restype = (w.DWORD, w.BOOL, w.DWORD), w.HANDLE
        self.api.ResumeThread.argtypes, self.api.ResumeThread.restype = (w.HANDLE,), w.DWORD
        self.thread_entry_type = ThreadEntry
        self.handle = self.api.CreateJobObjectW(None, None)
        if not self.handle:
            raise c.WinError(c.get_last_error())
        limits = Extended()
        limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not self.api.SetInformationJobObject(self.handle, 9, c.byref(limits), c.sizeof(limits)):
            error = c.WinError(c.get_last_error())
            self.close()
            raise error

    def attach(self, process):
        import ctypes as c
        if not self.api.AssignProcessToJobObject(self.handle, int(process._handle)):
            raise c.WinError(c.get_last_error())

    def resume(self, process):
        """Resume only the primary thread of our still-suspended worker.

        Popen closes the initial thread handle. The documented thread snapshot API recovers
        its ID without letting a venv launcher spawn a child before assignment to the job.
        """
        import ctypes as c
        snapshot = self.api.CreateToolhelp32Snapshot(0x4, 0)  # TH32CS_SNAPTHREAD
        if snapshot == c.c_void_p(-1).value:
            raise c.WinError(c.get_last_error())
        entry = self.thread_entry_type()
        entry.size = c.sizeof(entry)
        try:
            available = self.api.Thread32First(snapshot, c.byref(entry))
            while available:
                if entry.owner == process.pid:
                    thread = self.api.OpenThread(0x2, False, entry.id)  # THREAD_SUSPEND_RESUME
                    if not thread:
                        raise c.WinError(c.get_last_error())
                    try:
                        if self.api.ResumeThread(thread) != 1:
                            raise OSError("worker primary thread did not have exactly one suspension")
                    finally:
                        self.api.CloseHandle(thread)
                    return
                available = self.api.Thread32Next(snapshot, c.byref(entry))
            raise ProcessLookupError("suspended worker has no primary thread")
        finally:
            self.api.CloseHandle(snapshot)

    def track(self):
        """Open every process now in the job, keeping each handle until `close`, so that
        `peak_working_set` can read a process's peak after it has exited. A process that starts
        and exits between two calls is not seen."""
        import ctypes as c
        from ctypes import wintypes as w
        if not hasattr(self, "_tracked"):
            self._tracked = {}
            self.api.QueryInformationJobObject.argtypes = (w.HANDLE, c.c_int, w.LPVOID, w.DWORD, w.LPVOID)
            self.api.QueryInformationJobObject.restype = w.BOOL
            self.api.OpenProcess.argtypes, self.api.OpenProcess.restype = (w.DWORD, w.BOOL, w.DWORD), w.HANDLE
        capacity = 256

        class ProcessIds(c.Structure):
            _fields_ = [("assigned", w.DWORD), ("listed", w.DWORD), ("ids", c.c_size_t * capacity)]
        ids = ProcessIds()
        # JobObjectBasicProcessIdList; a list longer than `capacity` fails, and is not tracked.
        if not self.handle or not self.api.QueryInformationJobObject(self.handle, 3, c.byref(ids), c.sizeof(ids), None):
            return
        for pid in ids.ids[:ids.listed]:
            if pid not in self._tracked:
                process = self.api.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
                if process:
                    self._tracked[pid] = process

    def peak_working_set(self):
        """The largest peak working set, in bytes, of the processes `track` has seen; None if none."""
        import ctypes as c
        from ctypes import wintypes as w

        class Counters(c.Structure):
            _fields_ = [("cb", w.DWORD), ("faults", w.DWORD), ("peak_working_set", c.c_size_t)] + [
                (name, c.c_size_t) for name in ("working_set", "peak_paged", "paged", "peak_nonpaged", "nonpaged",
                                                "pagefile", "peak_pagefile")]
        psapi = c.WinDLL("psapi")
        psapi.GetProcessMemoryInfo.argtypes = (w.HANDLE, c.POINTER(Counters), w.DWORD)
        psapi.GetProcessMemoryInfo.restype = w.BOOL
        peaks = []
        for process in getattr(self, "_tracked", {}).values():
            counters = Counters(cb=c.sizeof(Counters))
            if psapi.GetProcessMemoryInfo(process, c.byref(counters), counters.cb):
                peaks.append(counters.peak_working_set)
        return max(peaks) if peaks else None

    def close(self):
        if self.handle:
            handle, self.handle = self.handle, None
            self.api.CloseHandle(handle)
        for process in getattr(self, "_tracked", {}).values():
            self.api.CloseHandle(process)
        self._tracked = {}
