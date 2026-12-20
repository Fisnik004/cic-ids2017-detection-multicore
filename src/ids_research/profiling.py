"""Resource measurement: wall time, CPU time, CPU utilisation, memory, and system description."""
from __future__ import annotations

import os
import platform
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from importlib import metadata

import numpy as np
import psutil


@dataclass
class Measurement:
    wall_s: float = 0.0
    cpu_user_s: float = 0.0
    cpu_system_s: float = 0.0
    cpu_util_mean_pct: float = 0.0        # system-wide, 100 % = all logical CPUs busy
    cpu_util_max_pct: float = 0.0
    busy_cores_mean: float = 0.0          # mean number of logical CPUs saturated (sum of per-core % / 100)
    rss_start_mb: float = 0.0
    rss_peak_mb: float = 0.0
    rss_delta_peak_mb: float = 0.0
    freq_mean_mhz: float = 0.0            # psutil value (nominal on Windows, kept for reference)
    freq_eff_mean_mhz: float = 0.0        # effective frequency from the Windows PDH counter
    page_faults: int = 0                  # page faults of the process tree during the block
    samples: int = 0
    extra: dict = field(default_factory=dict)

    @property
    def cpu_total_s(self) -> float:
        return self.cpu_user_s + self.cpu_system_s

    @property
    def effective_parallelism(self) -> float:
        """Process CPU time divided by wall time: how many cores the work kept busy on average."""
        return self.cpu_total_s / self.wall_s if self.wall_s > 0 else 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("extra")
        d["cpu_total_s"] = self.cpu_total_s
        d["effective_parallelism"] = self.effective_parallelism
        d.update(self.extra)
        return d


def _tree_rss(proc: psutil.Process) -> int:
    """Resident set size of a process plus its children (joblib/loky workers)."""
    total = 0
    try:
        total = proc.memory_info().rss
        for child in proc.children(recursive=True):
            try:
                total += child.memory_info().rss
            except psutil.Error:
                pass
    except psutil.Error:
        pass
    return total


def _tree_cpu(proc: psutil.Process) -> tuple[float, float]:
    user = system = 0.0
    procs = [proc]
    try:
        procs += proc.children(recursive=True)
    except psutil.Error:
        pass
    for p in procs:
        try:
            t = p.cpu_times()
            user += t.user
            system += t.system
        except psutil.Error:
            pass
    return user, system


class _EffectiveFrequency:
    """Effective CPU frequency = nominal frequency x '% Processor Performance' (Windows PDH).

    psutil reports a fixed nominal value on Windows; the PDH counter includes turbo and
    throttling, averaged over all logical processors since the previous collection."""

    def __init__(self):
        self.ok = False
        try:
            import win32pdh  # noqa: PLC0415
            self._pdh = win32pdh
            self._q = win32pdh.OpenQuery()
            base = r"\Processor Information(_Total)"
            self._perf = win32pdh.AddCounter(self._q, base + r"\% Processor Performance")
            self._freq = win32pdh.AddCounter(self._q, base + r"\Processor Frequency")
            win32pdh.CollectQueryData(self._q)
            self.ok = True
        except Exception:  # noqa: BLE001
            pass

    def sample(self) -> float | None:
        if not self.ok:
            return None
        try:
            pdh = self._pdh
            pdh.CollectQueryData(self._q)
            perf = pdh.GetFormattedCounterValue(self._perf, pdh.PDH_FMT_DOUBLE)[1]
            freq = pdh.GetFormattedCounterValue(self._freq, pdh.PDH_FMT_DOUBLE)[1]
            return freq * perf / 100.0
        except Exception:  # noqa: BLE001
            return None

    def close(self) -> None:
        if self.ok:
            try:
                self._pdh.CloseQuery(self._q)
            except Exception:  # noqa: BLE001
                pass


def _page_faults(proc: psutil.Process) -> int:
    try:
        return int(getattr(proc.memory_info(), "num_page_faults", 0))
    except psutil.Error:
        return 0


class ResourceMonitor:
    """Samples CPU utilisation and memory in a background thread while a block of code runs.

    Child-process CPU time is accumulated from the last sample at which each child was seen,
    so short-lived worker pools are included in cpu_user_s / cpu_system_s.
    """

    def __init__(self, interval: float = 0.1):
        self.interval = interval
        self.proc = psutil.Process(os.getpid())
        self._stop = threading.Event()
        self._cpu, self._percore, self._rss, self._freq = [], [], [], []
        self._child_cpu: dict[int, tuple[float, float]] = {}
        self._child_pf: dict[int, int] = {}
        self._eff: list[float] = []
        self.result = Measurement()

    def _sample(self) -> None:
        self._cpu.append(psutil.cpu_percent(interval=None))
        self._percore.append(sum(psutil.cpu_percent(interval=None, percpu=True)) / 100.0)
        self._rss.append(_tree_rss(self.proc))
        try:
            for child in self.proc.children(recursive=True):
                try:
                    t = child.cpu_times()
                    self._child_cpu[child.pid] = (t.user, t.system)
                    self._child_pf[child.pid] = _page_faults(child)
                except psutil.Error:
                    pass
        except psutil.Error:
            pass
        e = self._pdh.sample()
        if e:
            self._eff.append(e)
        f = psutil.cpu_freq()
        if f is not None:
            self._freq.append(f.current)

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            self._sample()

    def __enter__(self) -> "ResourceMonitor":
        psutil.cpu_percent(interval=None)
        psutil.cpu_percent(interval=None, percpu=True)
        self._rss0 = _tree_rss(self.proc)
        self._t0 = self.proc.cpu_times()
        self._pf0 = _page_faults(self.proc)
        self._pdh = _EffectiveFrequency()
        # Worker pools (e.g. loky) are reused across calls: remember the CPU time each
        # existing child had already used, so that only work done inside the block counts.
        self._child_base: dict[int, tuple[float, float]] = {}
        self._child_pf_base: dict[int, int] = {}
        try:
            for child in self.proc.children(recursive=True):
                try:
                    t = child.cpu_times()
                    self._child_base[child.pid] = (t.user, t.system)
                    self._child_pf_base[child.pid] = _page_faults(child)
                except psutil.Error:
                    pass
        except psutil.Error:
            pass
        self._wall0 = time.perf_counter()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        wall = time.perf_counter() - self._wall0
        self._stop.set()
        self._thread.join()
        self._sample()
        self._pdh.close()
        t1 = self.proc.cpu_times()
        pf = (_page_faults(self.proc) - self._pf0) + sum(
            v - self._child_pf_base.get(pid, 0) for pid, v in self._child_pf.items())
        base = self._child_base
        child_user = sum(v[0] - base.get(pid, (0.0, 0.0))[0] for pid, v in self._child_cpu.items())
        child_sys = sum(v[1] - base.get(pid, (0.0, 0.0))[1] for pid, v in self._child_cpu.items())
        # Samples are taken after a full interval; the very first one (index 0) already
        # covers the work, so all samples are used.
        cpu = np.array(self._cpu or [0.0])
        rss = np.array(self._rss or [self._rss0])
        self.result = Measurement(
            wall_s=wall,
            cpu_user_s=(t1.user - self._t0.user) + child_user,
            cpu_system_s=(t1.system - self._t0.system) + child_sys,
            cpu_util_mean_pct=float(cpu.mean()),
            cpu_util_max_pct=float(cpu.max()),
            busy_cores_mean=float(np.mean(self._percore)) if self._percore else 0.0,
            rss_start_mb=self._rss0 / 2**20,
            rss_peak_mb=float(rss.max()) / 2**20,
            rss_delta_peak_mb=(float(rss.max()) - self._rss0) / 2**20,
            freq_mean_mhz=float(np.mean(self._freq)) if self._freq else 0.0,
            freq_eff_mean_mhz=float(np.mean(self._eff)) if self._eff else 0.0,
            page_faults=int(pf),
            samples=len(self._cpu),
        )


@contextmanager
def measure(interval: float = 0.1):
    mon = ResourceMonitor(interval)
    with mon:
        yield mon


PACKAGES = ["numpy", "pandas", "pyarrow", "scikit-learn", "scipy", "shap", "psutil", "joblib",
            "threadpoolctl", "matplotlib", "plotly", "streamlit", "pytest", "python-docx"]


def system_info() -> dict:
    vm = psutil.virtual_memory()
    freq = psutil.cpu_freq()
    info = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "cpu_freq_max_mhz": freq.max if freq else None,
        "ram_total_gb": round(vm.total / 2**30, 2),
        "ram_available_gb_at_start": round(vm.available / 2**30, 2),
        "python": sys.version.split()[0],
        "packages": {},
    }
    try:
        import winreg  # noqa: PLC0415
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        info["cpu_name"] = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    except Exception:  # noqa: BLE001
        info["cpu_name"] = platform.processor()
    batt = psutil.sensors_battery() if hasattr(psutil, "sensors_battery") else None
    info["on_ac_power"] = None if batt is None else bool(batt.power_plugged)
    for pkg in PACKAGES:
        try:
            info["packages"][pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    try:
        from threadpoolctl import threadpool_info  # noqa: PLC0415
        info["threadpools"] = [
            {k: v for k, v in tp.items() if k in ("user_api", "internal_api", "num_threads", "version", "architecture")}
            for tp in threadpool_info()
        ]
    except Exception:  # noqa: BLE001
        pass
    return info


# --------------------------------------------------------------------------- revision: run controls
def core_topology() -> list[list[int]]:
    """Logical CPUs grouped by physical core (Windows GetLogicalProcessorInformation)."""
    import ctypes  # noqa: PLC0415
    import ctypes.wintypes as wt  # noqa: PLC0415

    class _Cache(ctypes.Structure):
        _fields_ = [("Level", ctypes.c_ubyte), ("Assoc", ctypes.c_ubyte), ("LineSize", wt.WORD),
                    ("Size", wt.DWORD), ("Type", ctypes.c_int)]

    class _U(ctypes.Union):
        _fields_ = [("Flags", ctypes.c_ubyte), ("Node", wt.DWORD), ("Cache", _Cache),
                    ("R", ctypes.c_ulonglong * 2)]

    class _SLPI(ctypes.Structure):
        _fields_ = [("Mask", ctypes.c_size_t), ("Rel", ctypes.c_int), ("U", _U)]

    try:
        k = ctypes.windll.kernel32
        n = wt.DWORD(0)
        k.GetLogicalProcessorInformation(None, ctypes.byref(n))
        buf = (_SLPI * (n.value // ctypes.sizeof(_SLPI)))()
        if not k.GetLogicalProcessorInformation(buf, ctypes.byref(n)):
            raise OSError
        cores = [[i for i in range(64) if s.Mask >> i & 1] for s in buf if s.Rel == 0]
        return sorted(cores)
    except Exception:  # noqa: BLE001
        n = psutil.cpu_count(logical=True)
        return [[i] for i in range(n)]


def physical_first_cpus() -> list[int]:
    """CPU order that uses one logical CPU of every physical core before any SMT sibling."""
    cores = core_topology()
    depth = max(len(c) for c in cores)
    return [c[d] for d in range(depth) for c in cores if d < len(c)]


@contextmanager
def pinned(p: int | None):
    """Restrict this process (and threads it creates) to the first p CPUs of physical_first_cpus."""
    proc = psutil.Process()
    old = proc.cpu_affinity()
    if p is not None:
        proc.cpu_affinity(physical_first_cpus()[:p])
    try:
        yield
    finally:
        proc.cpu_affinity(old)


def _powercfg(*args: str) -> str:
    import subprocess  # noqa: PLC0415
    return subprocess.run(["powercfg", *args], capture_output=True, text=True, check=True).stdout


def max_processor_state() -> int:
    """Current AC 'maximum processor state' (%) of the active power plan."""
    out = _powercfg("/query", "SCHEME_CURRENT", "SUB_PROCESSOR", "PROCTHROTTLEMAX")
    for line in out.splitlines():
        if "Current AC Power Setting Index" in line:
            return int(line.split(":")[-1].strip(), 16)
    raise RuntimeError("could not read PROCTHROTTLEMAX")


@contextmanager
def max_state(pct: int):
    """Temporarily set the maximum processor state; 99% disables turbo boost on Intel laptops.
    The previous value is restored even if the body raises."""
    old = max_processor_state()
    _powercfg("/setacvalueindex", "SCHEME_CURRENT", "SUB_PROCESSOR", "PROCTHROTTLEMAX", str(pct))
    _powercfg("/setactive", "SCHEME_CURRENT")
    time.sleep(2)
    try:
        yield
    finally:
        _powercfg("/setacvalueindex", "SCHEME_CURRENT", "SUB_PROCESSOR", "PROCTHROTTLEMAX", str(old))
        _powercfg("/setactive", "SCHEME_CURRENT")


def background_load(seconds: float = 1.0) -> dict:
    """System-wide CPU use and free memory just before a measurement (other programs' load)."""
    return {"bg_cpu_pct": psutil.cpu_percent(interval=seconds),
            "bg_free_mem_mb": psutil.virtual_memory().available / 2**20}
