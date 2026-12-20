"""System available-memory watch + automatic timing_valid (LIV-015).

Until LIV-014 `timing_valid` in the bench json only echoed --timing_valid; the reviewer then compared the
min_sys_avail_mb that A measured outside the process against 2048 MB by hand (LIV-012 F arm: 204 MB, void).
MemWatch samples the system available memory in a daemon thread (Windows GlobalMemoryStatusEx via ctypes, else
psutil, else /proc/meminfo) and keeps the minimum per named window (e.g. 'run', 'timed'); judge() turns the
command-line value into the final verdict:

    timing_valid = False  if the measured min over the timed window is below MIN_AVAIL_MB (2048), reason recorded
                 = the --timing_valid value otherwise ('true' -> True, 'false' -> False, else None = unknown)
"""
import os
import sys
import threading
import time

MIN_AVAIL_MB = 2048.0


def sys_avail_mb():
    """System available physical memory in MB (None if it cannot be read)."""
    if sys.platform == 'win32':
        try:
            import ctypes

            class MEMSTAT(ctypes.Structure):
                _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong),
                            ('ullTotalPhys', ctypes.c_ulonglong), ('ullAvailPhys', ctypes.c_ulonglong),
                            ('ullTotalPageFile', ctypes.c_ulonglong), ('ullAvailPageFile', ctypes.c_ulonglong),
                            ('ullTotalVirtual', ctypes.c_ulonglong), ('ullAvailVirtual', ctypes.c_ulonglong),
                            ('ullAvailExtendedVirtual', ctypes.c_ulonglong)]
            m = MEMSTAT()
            m.dwLength = ctypes.sizeof(MEMSTAT)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return m.ullAvailPhys / 2 ** 20
        except Exception:                                   # noqa: BLE001
            pass
    try:
        import psutil
        return psutil.virtual_memory().available / 2 ** 20
    except Exception:                                       # noqa: BLE001
        pass
    try:
        with open('/proc/meminfo') as f:
            for line in f:
                if line.startswith('MemAvailable:'):
                    return int(line.split()[1]) / 1024
    except Exception:                                       # noqa: BLE001
        pass
    return None


def parse_flag(v):
    s = str(v).strip().lower()
    if s in ('true', 'yes', '1'):
        return True
    if s in ('false', 'no', '0'):
        return False
    return None


class MemWatch:
    """Background sampler; `window(name)` opens a named window (min over the samples taken while it is open)."""

    def __init__(self, period=0.2, reader=sys_avail_mb):
        self.period = float(period)
        self.reader = reader
        self.mins = {}
        self.open = set()
        self.n = 0
        self.first = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._th = None

    def sample(self):
        v = self.reader()
        if v is None:
            return None
        with self._lock:
            self.n += 1
            if self.first is None:
                self.first = v
            for w in self.open:
                self.mins[w] = v if w not in self.mins else min(self.mins[w], v)
        return v

    def _run(self):
        while not self._stop.is_set():
            self.sample()
            self._stop.wait(self.period)

    def start(self, *windows):
        for w in windows or ('run',):
            self.begin(w)
        if self._th is None:
            self._th = threading.Thread(target=self._run, name='memwatch', daemon=True)
            self._th.start()
        return self

    def begin(self, name):
        with self._lock:
            self.open.add(name)
        self.sample()

    def end(self, name):
        self.sample()
        with self._lock:
            self.open.discard(name)

    def stop(self):
        self._stop.set()
        if self._th is not None:
            self._th.join(timeout=5)
        self.sample()

    def report(self):
        with self._lock:
            return dict(samples=self.n, period_s=self.period,
                        first_mb=round(self.first, 1) if self.first is not None else None,
                        min_mb={k: round(v, 1) for k, v in self.mins.items()})


def judge(arg, min_avail_mb, threshold=MIN_AVAIL_MB, window='timed'):
    """(timing_valid, reason) from the command-line value and the measured minimum."""
    want = parse_flag(arg)
    if min_avail_mb is None:
        return want, f'--timing_valid {arg}; system available memory not measured'
    if min_avail_mb < threshold:
        return False, (f'auto: min_sys_avail_mb {min_avail_mb:.1f} below {threshold:.0f} in the {window} window '
                       f'(--timing_valid {arg})')
    return want, f'--timing_valid {arg}; min_sys_avail_mb {min_avail_mb:.1f} not below {threshold:.0f} ({window})'


def apply(res, watch, arg, window='timed', threshold=MIN_AVAIL_MB):
    """Fill res with timing_valid / timing_valid_arg / timing_valid_reason / min_sys_avail_mb / memwatch."""
    rep = watch.report()
    m = rep['min_mb'].get(window)
    if m is None:
        m = rep['min_mb'].get('run')
        window = 'run' if m is not None else window
    ok, why = judge(arg, m, threshold, window)
    res.update(timing_valid=ok, timing_valid_arg=arg, timing_valid_reason=why, min_sys_avail_mb=m,
               min_sys_avail_mb_run=rep['min_mb'].get('run'), timing_valid_threshold_mb=threshold, memwatch=rep)
    return ok
