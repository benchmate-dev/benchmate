"""Metrics collection module for Benchmate CLI.

Collects RAM/VRAM usage during generation using psutil and optionally pynvml.
"""

import time
import threading
from dataclasses import dataclass
from typing import Optional


@dataclass
class ResourceSnapshot:
    """A point-in-time snapshot of resource usage."""
    ram_used_mb: float
    vram_used_mb: Optional[float]
    timestamp: float


@dataclass
class ResourceUsage:
    """Aggregated resource usage statistics over a measurement period.

    ``ram_avg_mb`` / ``ram_peak_mb`` are absolute system-wide values.
    ``ram_baseline_mb`` is the first sample taken before generation begins,
    so ``ram_used_mb`` (peak minus baseline) approximates the benchmark's
    own RAM footprint rather than whatever else is running on the host.

    Note: this is still a system-wide delta. Ollama runs as a separate
    process, so the delta is an approximation — accurate per-process
    accounting would require tracking the Ollama PID and is out of scope.
    """
    ram_avg_mb: float
    ram_peak_mb: float
    ram_baseline_mb: float = 0.0
    vram_avg_mb: Optional[float] = None
    vram_peak_mb: Optional[float] = None
    vram_baseline_mb: Optional[float] = None

    def to_dict(self) -> dict:
        """Serialize resource usage to a dictionary."""
        data = {
            "ram_avg_mb": round(self.ram_avg_mb, 1),
            "ram_peak_mb": round(self.ram_peak_mb, 1),
            "ram_baseline_mb": round(self.ram_baseline_mb, 1),
            "ram_used_mb": round(max(0.0, self.ram_peak_mb - self.ram_baseline_mb), 1),
        }
        if self.vram_avg_mb is not None:
            data["vram_avg_mb"] = round(self.vram_avg_mb, 1)
        if self.vram_peak_mb is not None:
            data["vram_peak_mb"] = round(self.vram_peak_mb, 1)
        if self.vram_peak_mb is not None and self.vram_baseline_mb is not None:
            data["vram_used_mb"] = round(
                max(0.0, self.vram_peak_mb - self.vram_baseline_mb), 1
            )
        return data


class ResourceMonitor:
    """Background thread that periodically samples RAM/VRAM usage.

    Usage:
        monitor = ResourceMonitor(interval=0.1)
        monitor.start()
        # ... run generation ...
        usage = monitor.stop()
    """

    def __init__(self, interval: float = 0.1):
        """Initialize the monitor.

        Args:
            interval: Sampling interval in seconds.
        """
        self.interval = interval
        self._snapshots: list[ResourceSnapshot] = []
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._nvml_handle = None

    def _init_nvml(self) -> bool:
        """Try to initialize NVML for VRAM monitoring.

        Returns:
            True if NVML was initialized successfully.
        """
        try:
            import warnings
            warnings.filterwarnings("ignore", category=FutureWarning, module="pynvml")
            import pynvml
            pynvml.nvmlInit()
            self._nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            return True
        except Exception:
            return False

    def _cleanup_nvml(self) -> None:
        """Shutdown NVML if it was initialized."""
        if self._nvml_handle is not None:
            try:
                import warnings
                warnings.filterwarnings("ignore", category=FutureWarning, module="pynvml")
                import pynvml
                pynvml.nvmlShutdown()
            except Exception:
                pass
            self._nvml_handle = None

    def _sample(self) -> ResourceSnapshot:
        """Take a single resource usage sample.

        Returns:
            ResourceSnapshot with current RAM and VRAM usage.
        """
        import psutil

        ram_used = psutil.virtual_memory().used / (1024 ** 2)
        vram_used = None

        if self._nvml_handle is not None:
            try:
                import warnings
                warnings.filterwarnings("ignore", category=FutureWarning, module="pynvml")
                import pynvml
                mem = pynvml.nvmlDeviceGetMemoryInfo(self._nvml_handle)
                vram_used = mem.used / (1024 ** 2)
            except Exception:
                vram_used = None

        return ResourceSnapshot(
            ram_used_mb=ram_used,
            vram_used_mb=vram_used,
            timestamp=time.monotonic(),
        )

    def _monitor_loop(self) -> None:
        """Background loop that collects resource snapshots."""
        while not self._stop_event.is_set():
            self._snapshots.append(self._sample())
            self._stop_event.wait(self.interval)

    def start(self) -> None:
        """Start background resource monitoring."""
        self._snapshots.clear()
        self._stop_event.clear()
        self._init_nvml()
        self._thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._thread.start()

    def stop(self) -> ResourceUsage:
        """Stop monitoring and return aggregated usage statistics.

        Returns:
            ResourceUsage with average and peak values.
        """
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

        # Take a final sample
        if self._snapshots:
            self._snapshots.append(self._sample())

        self._cleanup_nvml()

        if not self._snapshots:
            return ResourceUsage(ram_avg_mb=0.0, ram_peak_mb=0.0)

        ram_values = [s.ram_used_mb for s in self._snapshots]
        vram_values = [s.vram_used_mb for s in self._snapshots if s.vram_used_mb is not None]

        # The first sample is taken in start(), before the model is loaded,
        # so it serves as the baseline to subtract the host's idle usage.
        result = ResourceUsage(
            ram_avg_mb=sum(ram_values) / len(ram_values),
            ram_peak_mb=max(ram_values),
            ram_baseline_mb=ram_values[0],
        )

        if vram_values:
            result.vram_avg_mb = sum(vram_values) / len(vram_values)
            result.vram_peak_mb = max(vram_values)
            result.vram_baseline_mb = vram_values[0]

        return result
