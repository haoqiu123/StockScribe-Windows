"""Cheap, non-blocking runtime samples; no Docker socket or extra dependency."""
from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock


class RuntimeSampler:
    def __init__(self, proc: Path = Path('/proc'), cgroup: Path = Path('/sys/fs/cgroup')):
        self.proc, self.cgroup = proc, cgroup
        self._lock = Lock()
        self._previous = (time.monotonic(), self._cpu_seconds(), self._host_cpu())
        self._cached: dict | None = None

    @staticmethod
    def _numbers(path: Path) -> dict[str, int]:
        try:
            return {key: int(value) for key, value in (line.split() for line in path.read_text().splitlines())}
        except (OSError, ValueError):
            return {}

    def _cpu_seconds(self) -> float:
        usage = self._numbers(self.cgroup / 'cpu.stat').get('usage_usec')
        return usage / 1_000_000 if usage is not None else time.process_time()

    def _host_cpu(self) -> tuple[int, int] | None:
        try:
            # guest/guest_nice are already included in user/nice.
            ticks = [int(n) for n in (self.proc / 'stat').read_text().splitlines()[0].split()[1:9]]
            return sum(ticks), ticks[7]
        except (OSError, ValueError, IndexError):
            return None

    def _capacity(self) -> float:
        capacity = float(os.cpu_count() or 1)
        if hasattr(os, 'sched_getaffinity'):
            try:
                capacity = min(capacity, len(os.sched_getaffinity(0)))
            except OSError:
                pass
        try:
            quota, period = (self.cgroup / 'cpu.max').read_text().split()
            if quota != 'max':
                capacity = min(capacity, int(quota) / int(period))
        except (OSError, ValueError, ZeroDivisionError):
            pass
        return max(capacity, 0.01)

    def _memory(self) -> int | None:
        if os.name == 'nt':
            return self._windows_memory()
        try:
            total = int((self.cgroup / 'memory.current').read_text())
            # Match Docker's working-set display, excluding reclaimable cache.
            return max(0, total - self._numbers(self.cgroup / 'memory.stat').get('inactive_file', 0))
        except (OSError, ValueError):
            try:
                pages = int((self.proc / 'self/statm').read_text().split()[1])
                return pages * os.sysconf('SC_PAGE_SIZE')
            except (OSError, ValueError, IndexError):
                return None

    @staticmethod
    def _windows_memory() -> int | None:
        """Return process working set on Windows, where /proc is unavailable."""
        import ctypes
        from ctypes import wintypes

        class MemoryCounters(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in (
                    'PeakWorkingSetSize', 'WorkingSetSize', 'QuotaPeakPagedPoolUsage',
                    'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
                    'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage',
                )
            ]

        try:
            kernel = ctypes.WinDLL('kernel32', use_last_error=True)
            kernel.GetCurrentProcess.restype = wintypes.HANDLE
            query = kernel.K32GetProcessMemoryInfo
            query.argtypes = [wintypes.HANDLE, ctypes.POINTER(MemoryCounters), wintypes.DWORD]
            query.restype = wintypes.BOOL
            counters = MemoryCounters()
            counters.cb = ctypes.sizeof(counters)
            if query(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
                return counters.WorkingSetSize
        except (OSError, AttributeError):
            pass
        return None

    def sample(self) -> dict:
        with self._lock:
            now = time.monotonic()
            before, cpu_before, host_before = self._previous
            if self._cached is not None and now - before < 1:
                return dict(self._cached)
            cpu, host = self._cpu_seconds(), self._host_cpu()
            elapsed = now - before
            capacity = self._capacity()
            cores = max(0, (cpu - cpu_before) / elapsed) if elapsed >= 0.1 else None
            steal = None
            if host and host_before and host[0] > host_before[0]:
                steal = round(100 * max(0, host[1] - host_before[1]) / (host[0] - host_before[0]), 1)
            self._previous = now, cpu, host
            self._cached = {
                'sampled_at': datetime.now(timezone.utc).isoformat(),
                'cpu_percent': round(min(100, cores / capacity * 100), 1) if cores is not None else None,
                'cpu_cores_used': round(cores, 2) if cores is not None else None,
                'cpu_capacity': capacity,
                'memory_bytes': self._memory(),
                'host_cpu_steal_percent': steal,
            }
            return dict(self._cached)
