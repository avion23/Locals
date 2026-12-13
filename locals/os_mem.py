"""Sub-microsecond macOS & POSIX physical memory headroom and VM pressure reader.

Pure core ``compute_headroom`` enforces unified-memory conservation without double-counting
this process's own Metal allocations; edge readers use preallocated thread-local ``ctypes``
structs (``host_statistics64``, ``task_info(TASK_VM_INFO)``, ``sysctlbyname``) on macOS with
a clean POSIX/``/proc/meminfo`` fallback elsewhere.

Note: ``os_proc_available_memory()`` is ``API_UNAVAILABLE(macos)`` (returns 0 on macOS) and is
never used.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import sys
import threading
from dataclasses import dataclass
from typing import Optional, Tuple

PRESSURE_NORMAL = 1
PRESSURE_WARN = 2
PRESSURE_CRITICAL = 4

_HOST_VM_INFO64 = 4
_TASK_VM_INFO = 22


@dataclass(frozen=True)
class MemSnapshot:
    phys_bytes: int
    gpu_limit_bytes: int
    used_sys_bytes: int
    self_footprint_bytes: int
    other_used_bytes: int
    pressure_level: int
    available_headroom_bytes: int
    effective_limit_bytes: int


def compute_headroom(
    *,
    phys_bytes: int,
    gpu_limit_bytes: int,
    used_sys_bytes: int,
    self_footprint_bytes: int,
    pressure_level: int = PRESSURE_NORMAL,
    os_reserve_bytes: Optional[int] = None,
) -> MemSnapshot:
    """Pure unified-memory conservation law.

    ``used_sys_bytes`` includes Metal wired buffers owned by this process, which are also inside
    ``self_footprint_bytes``. Subtracting ``self_footprint_bytes`` yields ``other_used_bytes``
    without double-counting loaded model weights when sizing ``effective_limit_bytes``.
    """
    phys = max(0, int(phys_bytes))
    gpu = max(0, int(gpu_limit_bytes)) if gpu_limit_bytes else phys
    used_sys = max(0, int(used_sys_bytes))
    self_fp = max(0, int(self_footprint_bytes))
    pressure = int(pressure_level)

    reserve = (
        max(0, int(os_reserve_bytes))
        if os_reserve_bytes is not None
        else max(4 << 30, phys // 16)
    )

    other_used = max(0, used_sys - self_fp)
    h_normal = max(0, phys - other_used - reserve)

    if pressure >= PRESSURE_CRITICAL:
        h_budget = min(h_normal, self_fp)
    elif pressure >= PRESSURE_WARN:
        r_warn = max(2 << 30, phys // 20)
        h_budget = max(0, min(h_normal - r_warn, self_fp + (512 << 20)))
    else:
        h_budget = h_normal

    eff_limit = min(gpu, h_budget) if gpu > 0 else h_budget
    return MemSnapshot(
        phys_bytes=phys,
        gpu_limit_bytes=gpu,
        used_sys_bytes=used_sys,
        self_footprint_bytes=self_fp,
        other_used_bytes=other_used,
        pressure_level=pressure,
        available_headroom_bytes=h_budget,
        effective_limit_bytes=eff_limit,
    )


class _VmStatistics64(ctypes.Structure):
    _fields_ = [
        ("free_count", ctypes.c_uint32),
        ("active_count", ctypes.c_uint32),
        ("inactive_count", ctypes.c_uint32),
        ("wire_count", ctypes.c_uint32),
        ("zero_fill_count", ctypes.c_uint64),
        ("reactivations", ctypes.c_uint64),
        ("pageins", ctypes.c_uint64),
        ("pageouts", ctypes.c_uint64),
        ("faults", ctypes.c_uint64),
        ("cow_faults", ctypes.c_uint64),
        ("lookups", ctypes.c_uint64),
        ("hits", ctypes.c_uint64),
        ("purges", ctypes.c_uint64),
        ("purgeable_count", ctypes.c_uint32),
        ("speculative_count", ctypes.c_uint32),
        ("decompressions", ctypes.c_uint64),
        ("compressions", ctypes.c_uint64),
        ("swapins", ctypes.c_uint64),
        ("swapouts", ctypes.c_uint64),
        ("compressor_page_count", ctypes.c_uint32),
        ("throttled_count", ctypes.c_uint32),
        ("external_page_count", ctypes.c_uint32),
        ("internal_page_count", ctypes.c_uint32),
        ("total_uncompressed_pages_in_compressor", ctypes.c_uint64),
    ]


class _TaskVmInfo(ctypes.Structure):
    _fields_ = [
        ("virtual_size", ctypes.c_uint64),
        ("region_count", ctypes.c_int32),
        ("page_size", ctypes.c_int32),
        ("resident_size", ctypes.c_uint64),
        ("resident_size_peak", ctypes.c_uint64),
        ("device", ctypes.c_uint64),
        ("device_peak", ctypes.c_uint64),
        ("internal", ctypes.c_uint64),
        ("internal_peak", ctypes.c_uint64),
        ("external", ctypes.c_uint64),
        ("external_peak", ctypes.c_uint64),
        ("reusable", ctypes.c_uint64),
        ("reusable_peak", ctypes.c_uint64),
        ("purgeable_volatile_pmap", ctypes.c_uint64),
        ("purgeable_volatile_resident", ctypes.c_uint64),
        ("purgeable_volatile_virtual", ctypes.c_uint64),
        ("compressed", ctypes.c_uint64),
        ("compressed_peak", ctypes.c_uint64),
        ("compressed_lifetime", ctypes.c_uint64),
        ("phys_footprint", ctypes.c_uint64),
        ("_tail", ctypes.c_uint64 * 28),
    ]


_VM_STAT_COUNT = ctypes.sizeof(_VmStatistics64) // 4
_TASK_VM_COUNT = ctypes.sizeof(_TaskVmInfo) // 4

_DARWIN_INIT_LOCK = threading.Lock()
_DARWIN_STATE: Optional[Tuple[ctypes.CDLL, int, int, int, int]] = None
_TLS = threading.local()
_WIRED_LOCK = threading.Lock()
_LAST_WIRED_LIMIT: Optional[int] = None


def _init_darwin() -> Optional[Tuple[ctypes.CDLL, int, int, int, int]]:
    global _DARWIN_STATE
    if _DARWIN_STATE is not None:
        return _DARWIN_STATE
    with _DARWIN_INIT_LOCK:
        if _DARWIN_STATE is not None:
            return _DARWIN_STATE
        if sys.platform != "darwin":
            return None
        path = ctypes.util.find_library("c")
        if not path:
            return None
        libc = ctypes.CDLL(path)
        libc.mach_host_self.restype = ctypes.c_uint32
        libc.mach_task_self.restype = ctypes.c_uint32
        libc.host_statistics64.argtypes = [
            ctypes.c_uint32,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        libc.host_statistics64.restype = ctypes.c_int32
        libc.task_info.argtypes = [
            ctypes.c_uint32,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        libc.task_info.restype = ctypes.c_int32
        libc.sysctlbyname.argtypes = [
            ctypes.c_char_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        libc.sysctlbyname.restype = ctypes.c_int32

        memsize = ctypes.c_uint64(0)
        sz = ctypes.c_size_t(ctypes.sizeof(memsize))
        if libc.sysctlbyname(b"hw.memsize", ctypes.byref(memsize), ctypes.byref(sz), None, 0) != 0:
            return None
        pagesize = ctypes.c_uint32(0)
        psz = ctypes.c_size_t(ctypes.sizeof(pagesize))
        if libc.sysctlbyname(b"hw.pagesize", ctypes.byref(pagesize), ctypes.byref(psz), None, 0) != 0:
            pagesize.value = 16384
        host = int(libc.mach_host_self())
        task = int(libc.mach_task_self())
        _DARWIN_STATE = (libc, host, task, int(memsize.value), int(pagesize.value))
        return _DARWIN_STATE


def _tls_buffers():
    bufs = getattr(_TLS, "bufs", None)
    if bufs is None:
        bufs = (
            _VmStatistics64(),
            ctypes.c_uint32(_VM_STAT_COUNT),
            _TaskVmInfo(),
            ctypes.c_uint32(_TASK_VM_COUNT),
            ctypes.c_int32(PRESSURE_NORMAL),
            ctypes.c_size_t(ctypes.sizeof(ctypes.c_int32)),
        )
        _TLS.bufs = bufs
    return bufs


def _read_darwin_raw() -> Optional[Tuple[int, int, int, int]]:
    st = _init_darwin()
    if st is None:
        return None
    libc, host, task, phys_bytes, page_size = st
    vm, vm_cnt, tvi, tvi_cnt, pressure, p_sz = _tls_buffers()

    vm_cnt.value = _VM_STAT_COUNT
    rc_vm = libc.host_statistics64(host, _HOST_VM_INFO64, ctypes.byref(vm), ctypes.byref(vm_cnt))
    if rc_vm != 0:
        return None

    tvi_cnt.value = _TASK_VM_COUNT
    rc_task = libc.task_info(task, _TASK_VM_INFO, ctypes.byref(tvi), ctypes.byref(tvi_cnt))
    self_fp = int(tvi.phys_footprint) if rc_task == 0 else 0

    p_sz.value = ctypes.sizeof(pressure)
    rc_p = libc.sysctlbyname(b"kern.memorystatus_vm_pressure_level", ctypes.byref(pressure), ctypes.byref(p_sz), None, 0)
    level = int(pressure.value) if rc_p == 0 else PRESSURE_NORMAL

    used_pages = max(
        0,
        int(vm.wire_count) + int(vm.internal_page_count) - int(vm.purgeable_count) + int(vm.compressor_page_count),
    )
    used_sys = used_pages * page_size
    return phys_bytes, used_sys, self_fp, level


def _read_posix_raw() -> Tuple[int, int, int, int]:
    page_size = 4096
    phys_bytes = 0
    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        phys_bytes = page_size * int(os.sysconf("SC_PHYS_PAGES"))
    except (ValueError, OSError, AttributeError):
        pass

    avail = 0
    total = phys_bytes
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            info = {}
            for line in f:
                k, _, rest = line.partition(":")
                if k in ("MemTotal", "MemAvailable", "MemFree"):
                    parts = rest.split()
                    if parts:
                        info[k] = int(parts[0]) * 1024
        total = info.get("MemTotal", phys_bytes)
        avail = info.get("MemAvailable", info.get("MemFree", 0))
    except OSError:
        try:
            avail = page_size * int(os.sysconf("SC_AVPHYS_PAGES"))
        except (ValueError, OSError, AttributeError):
            avail = total

    used_sys = max(0, total - avail) if total else 0
    self_fp = 0
    try:
        with open("/proc/self/statm", "r", encoding="utf-8") as f:
            parts = f.read().split()
            if len(parts) >= 2:
                self_fp = int(parts[1]) * page_size
    except OSError:
        pass

    level = PRESSURE_NORMAL
    if total > 0 and avail > 0:
        frac = avail / total
        if frac < 0.05:
            level = PRESSURE_CRITICAL
        elif frac < 0.12:
            level = PRESSURE_WARN
    return total, used_sys, self_fp, level


def read_raw_os_mem() -> Tuple[int, int, int, int]:
    """Return ``(phys_bytes, used_sys_bytes, self_footprint_bytes, pressure_level)``."""
    if sys.platform == "darwin":
        got = _read_darwin_raw()
        if got is not None:
            return got
    return _read_posix_raw()


def _env_os_reserve_bytes() -> Optional[int]:
    val = os.environ.get("LOCALS_OS_HEADROOM_GB")
    if not val:
        return None
    try:
        return max(0, int(float(val) * (1 << 30)))
    except ValueError:
        return None


def _default_gpu_limit() -> int:
    try:
        import mlx.core as mx

        return int(mx.device_info().get("max_recommended_working_set_size") or 0)
    except Exception:  # noqa: BLE001
        return 0


def read_mem_snapshot(
    gpu_limit_bytes: Optional[int] = None,
    *,
    mlx_self_bytes: Optional[int] = None,
    os_reserve_bytes: Optional[int] = None,
) -> MemSnapshot:
    """Read current OS memory telemetry and compute clamped unified-memory headroom."""
    phys, used_sys, self_fp, pressure = read_raw_os_mem()
    if mlx_self_bytes is None:
        try:
            import mlx.core as mx

            mlx_self = int(mx.get_active_memory()) + int(mx.get_cache_memory())
        except Exception:  # noqa: BLE001
            mlx_self = 0
    else:
        mlx_self = max(0, int(mlx_self_bytes))

    gpu = int(gpu_limit_bytes) if gpu_limit_bytes is not None else _default_gpu_limit()
    if gpu <= 0:
        gpu = phys
    reserve = os_reserve_bytes if os_reserve_bytes is not None else _env_os_reserve_bytes()
    return compute_headroom(
        phys_bytes=phys,
        gpu_limit_bytes=gpu,
        used_sys_bytes=used_sys,
        self_footprint_bytes=max(self_fp, mlx_self),
        pressure_level=pressure,
        os_reserve_bytes=reserve,
    )


def effective_wired_limit(gpu_limit_bytes: Optional[int] = None, *, mlx_self_bytes: Optional[int] = None) -> int:
    """Return ``min(max_recommended_working_set_size, available_headroom_bytes)``."""
    return read_mem_snapshot(gpu_limit_bytes, mlx_self_bytes=mlx_self_bytes).effective_limit_bytes


def set_clamped_wired_limit(
    gpu_limit_bytes: Optional[int] = None,
    *,
    hysteresis_bytes: int = 0,
) -> int:
    """Set Metal wired limit clamped to live OS headroom; returns applied limit in bytes."""
    global _LAST_WIRED_LIMIT
    snap = read_mem_snapshot(gpu_limit_bytes)
    limit = snap.effective_limit_bytes
    if limit <= 0:
        return 0
    try:
        import mlx.core as mx

        with _WIRED_LOCK:
            if (
                hysteresis_bytes > 0
                and _LAST_WIRED_LIMIT is not None
                and abs(limit - _LAST_WIRED_LIMIT) < hysteresis_bytes
                and snap.pressure_level < PRESSURE_WARN
            ):
                return _LAST_WIRED_LIMIT
            mx.set_wired_limit(limit)
            _LAST_WIRED_LIMIT = limit
    except Exception:  # noqa: BLE001
        pass
    return limit
