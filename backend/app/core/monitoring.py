"""Runtime resource and latency monitoring utilities."""

from __future__ import annotations

import os
import platform
import time
from typing import Any, Dict

import psutil
import torch


def get_system_resources() -> Dict[str, Any]:
    """Collect real host CPU, RAM, and PyTorch device measurements."""
    vm = psutil.virtual_memory()
    proc = psutil.Process(os.getpid())
    return {
        "os": platform.system(),
        "python_version": platform.python_version(),
        "cpu_info": platform.processor() or platform.machine(),
        "cpu_cores_logical": os.cpu_count() or 1,
        "cpu_percent": round(float(psutil.cpu_percent(interval=None)), 1),
        "total_ram_gb": round(vm.total / (1024**3), 2),
        "available_ram_gb": round(vm.available / (1024**3), 2),
        "ram_percent": round(float(vm.percent), 1),
        "process_rss_mb": round(proc.memory_info().rss / (1024**2), 2),
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }


class StageTimer:
    """Context manager measuring elapsed wall-clock milliseconds."""

    def __init__(self) -> None:
        self.start_ns: int = 0
        self.elapsed_ms: float = 0.0

    def __enter__(self) -> "StageTimer":
        self.start_ns = time.perf_counter_ns()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.elapsed_ms = (time.perf_counter_ns() - self.start_ns) / 1_000_000.0
