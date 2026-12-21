"""Portable hardware snapshots and best-effort stage resource monitoring."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import ctypes
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time


def _utc_now() -> str:
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _total_memory_bytes() -> int | None:
    if os.name == "nt":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong),
                ("memory_load", ctypes.c_ulong),
                ("total_physical", ctypes.c_ulonglong),
                ("available_physical", ctypes.c_ulonglong),
                ("total_page_file", ctypes.c_ulonglong),
                ("available_page_file", ctypes.c_ulonglong),
                ("total_virtual", ctypes.c_ulonglong),
                ("available_virtual", ctypes.c_ulonglong),
                ("available_extended_virtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.length = ctypes.sizeof(MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.total_physical)
        return None
    try:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, OSError, ValueError):
        return None


def _self_rss_bytes() -> int | None:
    try:
        import psutil

        process = psutil.Process()
        total = int(process.memory_info().rss)
        for child in process.children(recursive=True):
            try:
                total += int(child.memory_info().rss)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return total
    except ImportError:
        pass
    if os.name == "nt":
        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("page_fault_count", ctypes.c_ulong),
                ("peak_working_set_size", ctypes.c_size_t),
                ("working_set_size", ctypes.c_size_t),
                ("quota_peak_paged_pool_usage", ctypes.c_size_t),
                ("quota_paged_pool_usage", ctypes.c_size_t),
                ("quota_peak_non_paged_pool_usage", ctypes.c_size_t),
                ("quota_non_paged_pool_usage", ctypes.c_size_t),
                ("pagefile_usage", ctypes.c_size_t),
                ("peak_pagefile_usage", ctypes.c_size_t),
            ]

        counters = Counters()
        counters.cb = ctypes.sizeof(Counters)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(
            handle,
            ctypes.byref(counters),
            counters.cb,
        ):
            return int(counters.working_set_size)
        return None
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None


def _linux_meminfo_bytes(name: str) -> int | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith(f"{name}:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def _swap_total_bytes() -> int | None:
    if os.name != "nt":
        return _linux_meminfo_bytes("SwapTotal")
    try:
        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong),
                ("memory_load", ctypes.c_ulong),
                ("total_physical", ctypes.c_ulonglong),
                ("available_physical", ctypes.c_ulonglong),
                ("total_page_file", ctypes.c_ulonglong),
                ("available_page_file", ctypes.c_ulonglong),
                ("total_virtual", ctypes.c_ulonglong),
                ("available_virtual", ctypes.c_ulonglong),
                ("available_extended_virtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.length = ctypes.sizeof(MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return max(0, int(status.total_page_file - status.total_physical))
    except (AttributeError, OSError):
        pass
    return None


def _read_int_file(path: Path) -> int | None:
    try:
        value = path.read_text(encoding="utf-8").strip()
        if value == "max":
            return None
        return int(value)
    except (OSError, ValueError):
        return None


def _cgroup_memory() -> dict[str, int | None]:
    if os.name == "nt":
        return {"limit_bytes": None, "current_bytes": None, "peak_bytes": None}
    candidates = (
        (
            Path("/sys/fs/cgroup/memory.max"),
            Path("/sys/fs/cgroup/memory.current"),
            Path("/sys/fs/cgroup/memory.peak"),
        ),
        (
            Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
            Path("/sys/fs/cgroup/memory/memory.usage_in_bytes"),
            Path("/sys/fs/cgroup/memory/memory.max_usage_in_bytes"),
        ),
    )
    host_total = _total_memory_bytes()
    for limit_path, current_path, peak_path in candidates:
        if not limit_path.is_file():
            continue
        limit = _read_int_file(limit_path)
        if (
            limit is not None
            and host_total is not None
            and limit >= host_total * 16
        ):
            limit = None
        return {
            "limit_bytes": limit,
            "current_bytes": _read_int_file(current_path),
            "peak_bytes": _read_int_file(peak_path),
        }
    return {"limit_bytes": None, "current_bytes": None, "peak_bytes": None}


def _system_cpu_percent() -> float | None:
    try:
        import psutil

        return float(psutil.cpu_percent(interval=None))
    except ImportError:
        return None


def _system_disk_io_bytes() -> tuple[int, int] | None:
    try:
        import psutil

        counters = psutil.disk_io_counters()
        if counters is None:
            return None
        return int(counters.read_bytes), int(counters.write_bytes)
    except ImportError:
        return None


def _gpu_snapshot() -> list[dict[str, Any]]:
    command = [
        "nvidia-smi",
        "--query-gpu=index,name,uuid,memory.total,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        process = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        return []
    if process.returncode:
        return []
    rows: list[dict[str, Any]] = []
    for line in process.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 6:
            continue
        try:
            rows.append(
                {
                    "index": int(parts[0]),
                    "name": parts[1],
                    "uuid": parts[2],
                    "memory_total_mib": int(parts[3]),
                    "memory_used_mib": int(parts[4]),
                    "utilization_percent": int(parts[5]),
                }
            )
        except ValueError:
            continue
    return rows


def _directory_size_bytes(root: Path) -> int:
    total = 0
    if not root.exists():
        return total
    for path in root.rglob("*"):
        try:
            if path.is_file():
                total += path.stat().st_size
        except OSError:
            continue
    return total


THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def numerical_thread_snapshot() -> dict[str, Any]:
    """Thread settings of the numerical libraries, for the run record only.

    Thread counts are left to the libraries unless the user sets the three
    variables, and they can change the scores of a few model cells.  A run
    therefore records what it saw.  Nothing is configured here and no
    numerical library is imported: the variables are reported as the process
    received them, and the thread pools are those of the libraries that are
    already loaded when the snapshot is taken (the snapshot at the end of a
    run sees more of them than the one at the start).
    """
    variables = {name: os.environ.get(name, "unset") for name in THREAD_VARIABLES}
    try:
        affinity: int | None = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity = None
    pools: list[dict[str, Any]] | None
    try:
        from threadpoolctl import threadpool_info

        pools = sorted(
            (
                {
                    "user_api": pool.get("user_api"),
                    "internal_api": pool.get("internal_api"),
                    "prefix": pool.get("prefix"),
                    "num_threads": pool.get("num_threads"),
                }
                for pool in threadpool_info()
            ),
            key=lambda pool: (
                str(pool["user_api"]),
                str(pool["internal_api"]),
                str(pool["prefix"]),
            ),
        )
    except Exception:  # the record must never stop a run
        pools = None
    torch_threads: int | None = None
    torch_module = sys.modules.get("torch")
    if torch_module is not None:
        try:
            torch_threads = int(torch_module.get_num_threads())
        except Exception:
            torch_threads = None
    return {
        "variables": variables,
        "cpu_affinity_count": affinity,
        "loaded_thread_pools": pools,
        "torch_threads_if_loaded": torch_threads,
    }


def hardware_snapshot(work_root: str | Path | None = None) -> dict[str, Any]:
    root = Path(work_root).resolve() if work_root is not None else Path.cwd()
    disk = shutil.disk_usage(root if root.exists() else root.parent)
    host_memory = _total_memory_bytes()
    cgroup = _cgroup_memory()
    effective_memory = (
        min(host_memory, int(cgroup["limit_bytes"]))
        if host_memory is not None and cgroup["limit_bytes"] is not None
        else cgroup["limit_bytes"] or host_memory
    )
    return {
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "memory_total_bytes": host_memory,
        "memory_effective_limit_bytes": effective_memory,
        "swap_total_bytes": _swap_total_bytes(),
        "cgroup_memory": cgroup,
        "rss_bytes": _self_rss_bytes(),
        "gpus": _gpu_snapshot(),
        "selected_gpu_devices": os.environ.get("SLMR_GPU_DEVICES", "auto"),
        "cpu_workers": os.environ.get("SLMR_CPU_WORKERS", "auto"),
        "classical_n_jobs": os.environ.get(
            "SLMR_CLASSICAL_N_JOBS",
            "auto",
        ),
        "prediction_batch_size": os.environ.get(
            "SLMR_PREDICTION_BATCH_SIZE",
            "32768",
        ),
        "prediction_scheduler": os.environ.get(
            "SLMR_PREDICTION_SCHEDULER",
            "canonical",
        ),
        "numerical_threads": numerical_thread_snapshot(),
        "disk": {
            "path": str(root),
            "total_bytes": int(disk.total),
            "used_bytes": int(disk.used),
            "free_bytes": int(disk.free),
        },
    }


@dataclass
class ResourceMonitor:
    """Poll resource use while a stage executes.

    GPU figures are device-wide. Run the validation on an otherwise idle device
    so that the measured peak belongs to this artifact execution.
    """

    work_root: Path
    interval_seconds: float = 1.0
    telemetry_path: Path | None = None
    context: dict[str, Any] = field(default_factory=dict)
    _stop: threading.Event = field(default_factory=threading.Event, init=False)
    _thread: threading.Thread | None = field(default=None, init=False)
    _started: float = field(default=0.0, init=False)
    _samples: int = field(default=0, init=False)
    _peak_rss: int = field(default=0, init=False)
    _cpu_peak_percent: float = field(default=0.0, init=False)
    _cpu_percent_sum: float = field(default=0.0, init=False)
    _cpu_samples: int = field(default=0, init=False)
    _gpu_peak_memory: dict[int, int] = field(default_factory=dict, init=False)
    _gpu_peak_utilization: dict[int, int] = field(
        default_factory=dict,
        init=False,
    )
    _gpu_utilization_sum: dict[int, int] = field(
        default_factory=dict,
        init=False,
    )
    _disk_free_start: int | None = field(default=None, init=False)
    _disk_io_start: tuple[int, int] | None = field(default=None, init=False)

    def __enter__(self) -> "ResourceMonitor":
        self.work_root = Path(self.work_root).resolve()
        if self.telemetry_path is not None:
            self.telemetry_path = Path(self.telemetry_path).resolve()
            self.telemetry_path.parent.mkdir(parents=True, exist_ok=True)
        self._started = time.perf_counter()
        self._disk_free_start = shutil.disk_usage(self.work_root).free
        self._disk_io_start = _system_disk_io_bytes()
        self._sample()
        self._thread = threading.Thread(
            target=self._run,
            name="slmr-resource-monitor",
            daemon=True,
        )
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            self._sample()

    def _sample(self) -> None:
        self._samples += 1
        rss = _self_rss_bytes()
        if rss is not None:
            self._peak_rss = max(self._peak_rss, int(rss))
        cpu = _system_cpu_percent()
        if cpu is not None:
            self._cpu_peak_percent = max(self._cpu_peak_percent, cpu)
            self._cpu_percent_sum += cpu
            self._cpu_samples += 1
        gpu_snapshot = _gpu_snapshot()
        for gpu in gpu_snapshot:
            index = int(gpu["index"])
            memory = int(gpu["memory_used_mib"])
            utilization = int(gpu["utilization_percent"])
            self._gpu_peak_memory[index] = max(
                self._gpu_peak_memory.get(index, 0),
                memory,
            )
            self._gpu_peak_utilization[index] = max(
                self._gpu_peak_utilization.get(index, 0),
                utilization,
            )
            self._gpu_utilization_sum[index] = (
                self._gpu_utilization_sum.get(index, 0) + utilization
            )
        if self.telemetry_path is not None:
            cgroup = _cgroup_memory()
            payload = {
                "sample": self._samples,
                "generated_at_utc": _utc_now(),
                "elapsed_seconds": time.perf_counter() - self._started,
                "process_tree_rss_bytes": rss,
                "cgroup_memory_current_bytes": cgroup["current_bytes"],
                "cgroup_memory_peak_bytes": cgroup["peak_bytes"],
                "gpus": gpu_snapshot,
                **self.context,
            }
            with self.telemetry_path.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(payload, sort_keys=True, default=str) + "\n"
                )
                handle.flush()

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(2.0, self.interval_seconds * 2.0))
        self._sample()

    def summary(self) -> dict[str, Any]:
        elapsed = time.perf_counter() - self._started
        disk_free_end = shutil.disk_usage(self.work_root).free
        disk_io_end = _system_disk_io_bytes()
        gpu_rows = []
        for index in sorted(self._gpu_peak_memory):
            gpu_rows.append(
                {
                    "index": index,
                    "peak_memory_used_mib": self._gpu_peak_memory[index],
                    "peak_utilization_percent": self._gpu_peak_utilization.get(
                        index,
                        0,
                    ),
                    "mean_sampled_utilization_percent": (
                        self._gpu_utilization_sum.get(index, 0)
                        / max(1, self._samples)
                    ),
                }
            )
        return {
            "elapsed_seconds": elapsed,
            "samples": self._samples,
            "peak_process_tree_rss_bytes": (
                self._peak_rss if self._peak_rss else None
            ),
            "system_cpu_utilization": {
                "mean_sampled_percent": (
                    self._cpu_percent_sum / self._cpu_samples
                    if self._cpu_samples
                    else None
                ),
                "peak_sampled_percent": (
                    self._cpu_peak_percent if self._cpu_samples else None
                ),
                "samples": self._cpu_samples,
            },
            "gpu_device_wide": gpu_rows,
            "cgroup_memory": _cgroup_memory(),
            "telemetry_path": (
                str(self.telemetry_path)
                if self.telemetry_path is not None
                else None
            ),
            "disk_free_start_bytes": self._disk_free_start,
            "disk_free_end_bytes": int(disk_free_end),
            "disk_consumed_during_stage_bytes": (
                max(0, int(self._disk_free_start - disk_free_end))
                if self._disk_free_start is not None
                else None
            ),
            "system_disk_io": {
                "read_bytes_during_stage": (
                    max(0, disk_io_end[0] - self._disk_io_start[0])
                    if self._disk_io_start is not None
                    and disk_io_end is not None
                    else None
                ),
                "write_bytes_during_stage": (
                    max(0, disk_io_end[1] - self._disk_io_start[1])
                    if self._disk_io_start is not None
                    and disk_io_end is not None
                    else None
                ),
            },
        }


def final_resource_report(
    run_root: str | Path,
    stages: list[dict[str, Any]],
) -> dict[str, Any]:
    root = Path(run_root).resolve()
    elapsed = sum(
        float(stage.get("resources", {}).get("elapsed_seconds", 0.0))
        for stage in stages
    )
    peak_rss = max(
        (
            int(stage.get("resources", {}).get("peak_process_tree_rss_bytes"))
            for stage in stages
            if stage.get("resources", {}).get("peak_process_tree_rss_bytes")
            is not None
        ),
        default=None,
    )
    gpu_peak: dict[int, int] = {}
    gpu_utilization: dict[int, int] = {}
    gpu_utilization_weighted_sum: dict[int, float] = {}
    gpu_utilization_samples: dict[int, int] = {}
    cpu_peak = max(
        (
            float(
                stage.get("resources", {})
                .get("system_cpu_utilization", {})
                .get("peak_sampled_percent")
            )
            for stage in stages
            if stage.get("resources", {})
            .get("system_cpu_utilization", {})
            .get("peak_sampled_percent")
            is not None
        ),
        default=None,
    )
    for stage in stages:
        stage_resources = stage.get("resources", {})
        stage_samples = int(stage_resources.get("samples", 0))
        for row in stage_resources.get("gpu_device_wide", []):
            index = int(row["index"])
            gpu_peak[index] = max(
                gpu_peak.get(index, 0),
                int(row["peak_memory_used_mib"]),
            )
            gpu_utilization[index] = max(
                gpu_utilization.get(index, 0),
                int(row["peak_utilization_percent"]),
            )
            gpu_utilization_weighted_sum[index] = (
                gpu_utilization_weighted_sum.get(index, 0.0)
                + float(row["mean_sampled_utilization_percent"])
                * stage_samples
            )
            gpu_utilization_samples[index] = (
                gpu_utilization_samples.get(index, 0) + stage_samples
            )
    cpu_weighted_sum = 0.0
    cpu_samples = 0
    for stage in stages:
        cpu = (
            stage.get("resources", {})
            .get("system_cpu_utilization", {})
        )
        if cpu.get("mean_sampled_percent") is None:
            continue
        samples = int(cpu.get("samples", 0))
        cpu_weighted_sum += float(cpu["mean_sampled_percent"]) * samples
        cpu_samples += samples
    disk_read = sum(
        int(value)
        for stage in stages
        for value in [
            stage.get("resources", {})
            .get("system_disk_io", {})
            .get("read_bytes_during_stage")
        ]
        if value is not None
    )
    disk_write = sum(
        int(value)
        for stage in stages
        for value in [
            stage.get("resources", {})
            .get("system_disk_io", {})
            .get("write_bytes_during_stage")
        ]
        if value is not None
    )
    stage_summary = []
    for stage in stages:
        resources = stage.get("resources", {})
        cpu = resources.get("system_cpu_utilization", {})
        gpu_rows = resources.get("gpu_device_wide", [])
        stage_summary.append(
            {
                "name": stage.get("name"),
                "status": stage.get("status"),
                "elapsed_seconds": resources.get("elapsed_seconds"),
                "peak_process_tree_rss_bytes": resources.get(
                    "peak_process_tree_rss_bytes"
                ),
                "mean_sampled_system_cpu_percent": cpu.get(
                    "mean_sampled_percent"
                ),
                "peak_sampled_system_cpu_percent": cpu.get(
                    "peak_sampled_percent"
                ),
                "peak_device_wide_vram_mib": max(
                    (
                        int(row["peak_memory_used_mib"])
                        for row in gpu_rows
                    ),
                    default=None,
                ),
                "peak_device_wide_gpu_percent": max(
                    (
                        int(row["peak_utilization_percent"])
                        for row in gpu_rows
                    ),
                    default=None,
                ),
                "disk_consumed_bytes": resources.get(
                    "disk_consumed_during_stage_bytes"
                ),
                "system_disk_read_bytes": resources.get(
                    "system_disk_io",
                    {},
                ).get("read_bytes_during_stage"),
                "system_disk_write_bytes": resources.get(
                    "system_disk_io",
                    {},
                ).get("write_bytes_during_stage"),
            }
        )
    return {
        "hardware": hardware_snapshot(root),
        "total_stage_elapsed_seconds": elapsed,
        "peak_process_tree_rss_bytes": peak_rss,
        "mean_sampled_system_cpu_percent": (
            cpu_weighted_sum / cpu_samples if cpu_samples else None
        ),
        "peak_sampled_system_cpu_percent": cpu_peak,
        "gpu_peaks": [
            {
                "index": index,
                "peak_memory_used_mib": gpu_peak[index],
                "mean_sampled_utilization_percent": (
                    gpu_utilization_weighted_sum[index]
                    / gpu_utilization_samples[index]
                    if gpu_utilization_samples.get(index)
                    else None
                ),
                "peak_utilization_percent": gpu_utilization.get(index, 0),
            }
            for index in sorted(gpu_peak)
        ],
        "total_system_disk_read_bytes": disk_read,
        "total_system_disk_write_bytes": disk_write,
        "run_root_size_bytes": _directory_size_bytes(root),
        "stage_summary": stage_summary,
        "stages": [
            {
                "name": stage.get("name"),
                "status": stage.get("status"),
                "resources": stage.get("resources", {}),
            }
            for stage in stages
        ],
        "measurement_notes": [
            "Elapsed time is wall-clock time measured around each stage.",
            "RSS includes child processes when psutil is available.",
            "CPU utilization and disk I/O are system-wide sampled values.",
            "GPU values are device-wide; validation should use an idle GPU.",
        ],
    }
