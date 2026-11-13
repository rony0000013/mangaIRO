"""Stage-by-stage timing & system resource utilization tracker (CPU, RAM, GPU VRAM & utilization)."""

from __future__ import annotations

import os
import subprocess
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional

import psutil


class _GPUMonitor:
    """Lightweight GPU telemetry reader using pynvml when available, or nvidia-smi fallback."""

    def __init__(self, device_index: int = 0) -> None:
        self.device_index = device_index
        self._nvml = None
        self._handle = None
        self.gpu_name: str = "N/A"
        self.vram_total_mb: float = 0.0
        self._init_backend()

    def _init_backend(self) -> None:
        for mod_name in ("pynvml", "nvidia_ml_py"):
            try:
                nvml = __import__(mod_name)
                nvml.nvmlInit()
                handle = nvml.nvmlDeviceGetHandleByIndex(self.device_index)
                raw_name = nvml.nvmlDeviceGetName(handle)
                self.gpu_name = raw_name.decode("utf-8") if isinstance(raw_name, bytes) else str(raw_name)
                mem = nvml.nvmlDeviceGetMemoryInfo(handle)
                self.vram_total_mb = round(float(mem.total) / (1024.0**2), 2)
                self._nvml = nvml
                self._handle = handle
                return
            except Exception:
                continue

        # Fallback: single nvidia-smi probe for static metadata
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    f"--id={self.device_index}",
                    "--query-gpu=name,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3.0,
            ).strip()
            if out:
                parts = [p.strip() for p in out.split(",")]
                if len(parts) >= 2:
                    self.gpu_name = parts[0]
                    self.vram_total_mb = float(parts[1])
        except Exception:
            pass

    def sample(self) -> Dict[str, float]:
        """Return current device `vram_used_mb` and `gpu_util_percent`."""
        if self._nvml is not None and self._handle is not None:
            try:
                mem = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
                util = self._nvml.nvmlDeviceGetUtilizationRates(self._handle)
                return {
                    "vram_used_mb": float(mem.used) / (1024.0**2),
                    "gpu_util_percent": float(util.gpu),
                }
            except Exception:
                pass
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    f"--id={self.device_index}",
                    "--query-gpu=memory.used,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2.0,
            ).strip()
            if out:
                parts = [p.strip() for p in out.split(",")]
                if len(parts) >= 2:
                    return {
                        "vram_used_mb": float(parts[0]),
                        "gpu_util_percent": float(parts[1]),
                    }
        except Exception:
            pass
        return {}


@dataclass
class StageResourceMetrics:
    """Captured duration and hardware resource stats for one pipeline stage."""

    name: str
    duration_sec: float = 0.0
    samples: int = 0
    process_rss_mb_start: float = 0.0
    process_rss_mb_end: float = 0.0
    process_rss_mb_peak: float = 0.0
    system_ram_used_gb_peak: float = 0.0
    system_ram_percent_peak: float = 0.0
    system_cpu_percent_mean: float = 0.0
    system_cpu_percent_peak: float = 0.0
    process_cpu_percent_mean: float = 0.0
    process_cpu_percent_peak: float = 0.0
    gpu_vram_torch_peak_alloc_mb: float = 0.0
    gpu_vram_torch_peak_reserved_mb: float = 0.0
    gpu_vram_device_peak_mb: float = 0.0
    gpu_util_percent_mean: float = 0.0
    gpu_util_percent_peak: float = 0.0
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "duration_sec": round(self.duration_sec, 3),
            "samples": self.samples,
            "process_rss_mb_start": round(self.process_rss_mb_start, 2),
            "process_rss_mb_end": round(self.process_rss_mb_end, 2),
            "process_rss_mb_peak": round(self.process_rss_mb_peak, 2),
            "system_ram_used_gb_peak": round(self.system_ram_used_gb_peak, 3),
            "system_ram_percent_peak": round(self.system_ram_percent_peak, 2),
            "system_cpu_percent_mean": round(self.system_cpu_percent_mean, 2),
            "system_cpu_percent_peak": round(self.system_cpu_percent_peak, 2),
            "process_cpu_percent_mean": round(self.process_cpu_percent_mean, 2),
            "process_cpu_percent_peak": round(self.process_cpu_percent_peak, 2),
            "gpu_vram_torch_peak_alloc_mb": round(self.gpu_vram_torch_peak_alloc_mb, 2),
            "gpu_vram_torch_peak_reserved_mb": round(self.gpu_vram_torch_peak_reserved_mb, 2),
            "gpu_vram_device_peak_mb": round(self.gpu_vram_device_peak_mb, 2),
            "gpu_util_percent_mean": round(self.gpu_util_percent_mean, 2),
            "gpu_util_percent_peak": round(self.gpu_util_percent_peak, 2),
            "extra": self.extra,
        }


class PipelineTelemetry:
    """Tracks per-stage execution duration and continuous system resource utilization."""

    def __init__(self, sample_interval_sec: float = 0.5) -> None:
        self.sample_interval_sec = max(0.2, float(sample_interval_sec))
        self.proc = psutil.Process(os.getpid())
        self.gpu_monitor = _GPUMonitor()
        self.stages: List[StageResourceMetrics] = []
        self._run_t0: float = time.perf_counter()

        # Prime cpu_percent counters so first measurement isn't 0.0
        psutil.cpu_percent(interval=None)
        self.proc.cpu_percent(interval=None)

    def reset_run_clock(self) -> None:
        self._run_t0 = time.perf_counter()

    def _torch_cuda_available(self) -> bool:
        try:
            import torch

            return bool(torch.cuda.is_available())
        except Exception:
            return False

    @contextmanager
    def stage(self, name: str, extra: Optional[Dict[str, Any]] = None) -> Iterator[StageResourceMetrics]:
        """Measure elapsed wall time and background resource usage for a stage."""
        metrics = StageResourceMetrics(name=name, extra=dict(extra or {}))
        rss_start = self.proc.memory_info().rss / (1024.0**2)
        metrics.process_rss_mb_start = rss_start
        metrics.process_rss_mb_peak = rss_start

        if self._torch_cuda_available():
            import torch

            try:
                torch.cuda.reset_peak_memory_stats()
            except Exception:
                pass

        sys_cpu_vals: List[float] = []
        proc_cpu_vals: List[float] = []
        rss_vals: List[float] = [rss_start]
        ram_used_vals: List[float] = []
        ram_pct_vals: List[float] = []
        gpu_mem_vals: List[float] = []
        gpu_util_vals: List[float] = []

        stop_evt = threading.Event()

        def _collect_once() -> None:
            try:
                rss = self.proc.memory_info().rss / (1024.0**2)
                vm = psutil.virtual_memory()
                scpu = float(psutil.cpu_percent(interval=None))
                pcpu = float(self.proc.cpu_percent(interval=None))
                rss_vals.append(rss)
                ram_used_vals.append(vm.used / (1024.0**3))
                ram_pct_vals.append(float(vm.percent))
                sys_cpu_vals.append(scpu)
                proc_cpu_vals.append(pcpu)

                g = self.gpu_monitor.sample()
                if "vram_used_mb" in g:
                    gpu_mem_vals.append(g["vram_used_mb"])
                if "gpu_util_percent" in g:
                    gpu_util_vals.append(g["gpu_util_percent"])
            except Exception:
                pass

        def _sampler_loop() -> None:
            while not stop_evt.is_set():
                _collect_once()
                stop_evt.wait(self.sample_interval_sec)

        sampler = threading.Thread(target=_sampler_loop, name=f"telemetry-{name}", daemon=True)
        t0 = time.perf_counter()
        sampler.start()
        try:
            yield metrics
        finally:
            stop_evt.set()
            sampler.join(timeout=2.0)
            _collect_once()
            metrics.duration_sec = time.perf_counter() - t0
            metrics.process_rss_mb_end = self.proc.memory_info().rss / (1024.0**2)
            metrics.samples = len(sys_cpu_vals)

            if rss_vals:
                metrics.process_rss_mb_peak = max(rss_vals)
            if ram_used_vals:
                metrics.system_ram_used_gb_peak = max(ram_used_vals)
            if ram_pct_vals:
                metrics.system_ram_percent_peak = max(ram_pct_vals)
            if sys_cpu_vals:
                metrics.system_cpu_percent_mean = sum(sys_cpu_vals) / len(sys_cpu_vals)
                metrics.system_cpu_percent_peak = max(sys_cpu_vals)
            if proc_cpu_vals:
                metrics.process_cpu_percent_mean = sum(proc_cpu_vals) / len(proc_cpu_vals)
                metrics.process_cpu_percent_peak = max(proc_cpu_vals)
            if gpu_mem_vals:
                metrics.gpu_vram_device_peak_mb = max(gpu_mem_vals)
            if gpu_util_vals:
                metrics.gpu_util_percent_mean = sum(gpu_util_vals) / len(gpu_util_vals)
                metrics.gpu_util_percent_peak = max(gpu_util_vals)

            if self._torch_cuda_available():
                import torch

                try:
                    metrics.gpu_vram_torch_peak_alloc_mb = torch.cuda.max_memory_allocated() / (1024.0**2)
                    metrics.gpu_vram_torch_peak_reserved_mb = torch.cuda.max_memory_reserved() / (1024.0**2)
                except Exception:
                    pass

            self.stages.append(metrics)

    def build_summary(self, total_duration_sec: Optional[float] = None) -> Dict[str, Any]:
        """Aggregate per-stage stats and system hardware summary."""
        total = total_duration_sec if total_duration_sec is not None else (time.perf_counter() - self._run_t0)
        vm = psutil.virtual_memory()
        stage_dicts = [s.to_dict() for s in self.stages]
        return {
            "total_duration_sec": round(float(total), 3),
            "stage_timings_sec": {s["name"]: s["duration_sec"] for s in stage_dicts},
            "stage_telemetry": stage_dicts,
            "system_resource_summary": {
                "cpu_logical_cores": psutil.cpu_count(logical=True),
                "cpu_physical_cores": psutil.cpu_count(logical=False),
                "system_ram_total_gb": round(vm.total / (1024.0**3), 2),
                "peak_process_rss_mb": round(max((s.process_rss_mb_peak for s in self.stages), default=0.0), 2),
                "peak_system_ram_used_gb": round(max((s.system_ram_used_gb_peak for s in self.stages), default=0.0), 3),
                "peak_system_ram_percent": round(max((s.system_ram_percent_peak for s in self.stages), default=0.0), 2),
                "peak_system_cpu_percent": round(max((s.system_cpu_percent_peak for s in self.stages), default=0.0), 2),
                "gpu_name": self.gpu_monitor.gpu_name,
                "gpu_vram_total_mb": self.gpu_monitor.vram_total_mb,
                "peak_gpu_vram_device_mb": round(max((s.gpu_vram_device_peak_mb for s in self.stages), default=0.0), 2),
                "peak_gpu_vram_torch_alloc_mb": round(
                    max((s.gpu_vram_torch_peak_alloc_mb for s in self.stages), default=0.0), 2
                ),
                "peak_gpu_vram_torch_reserved_mb": round(
                    max((s.gpu_vram_torch_peak_reserved_mb for s in self.stages), default=0.0), 2
                ),
                "peak_gpu_util_percent": round(max((s.gpu_util_percent_peak for s in self.stages), default=0.0), 2),
            },
        }
