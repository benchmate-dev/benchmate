"""Hardware detection module for Benchmate CLI.

Automatically detects OS, CPU, RAM, and GPU information to include
in benchmark results.
"""

import platform
import os
import subprocess
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class GPUInfo:
    """Information about a detected GPU."""
    name: str
    memory_total_mb: float
    driver_version: str = "unknown"


@dataclass
class HardwareInfo:
    """Aggregated hardware information for the benchmark host."""
    os_name: str
    os_version: str
    cpu_name: str
    cpu_cores: int
    ram_total_gb: float
    gpu: Optional[GPUInfo] = None

    def to_dict(self) -> dict:
        """Serialize hardware info to a dictionary for JSON output."""
        data = {
            "os": f"{self.os_name} {self.os_version}",
            "cpu": self.cpu_name,
            "cpu_cores": self.cpu_cores,
            "ram_total_gb": round(self.ram_total_gb, 2),
        }
        if self.gpu:
            data["gpu"] = {
                "name": self.gpu.name,
                "memory_total_mb": round(self.gpu.memory_total_mb, 1),
                "driver_version": self.gpu.driver_version,
            }
        else:
            data["gpu"] = None
        return data


def _detect_os() -> tuple[str, str]:
    """Detect operating system name and version.

    Returns:
        Tuple of (os_name, os_version).
    """
    system = platform.system()
    if system == "Linux":
        try:
            import distro
            name = distro.name() or "Linux"
            version = distro.version() or platform.release()
        except ImportError:
            name = "Linux"
            version = platform.release()
    elif system == "Darwin":
        name = "macOS"
        version = platform.mac_ver()[0] or platform.release()
    elif system == "Windows":
        name = "Windows"
        version = platform.version()
    else:
        name = system
        version = platform.release()
    return name, version


def _detect_cpu() -> tuple[str, int]:
    """Detect CPU model and core count.

    Returns:
        Tuple of (cpu_name, core_count).
    """
    cpu_name = (platform.processor() or "").strip()

    # platform.processor() is often empty or generic (e.g. "arm", "i386")
    # on macOS and Windows — fall back to platform-specific lookups.
    generic = {"", "arm", "arm64", "i386", "x86_64", "amd64"}
    if cpu_name.lower() in generic:
        system = platform.system()
        if system == "Linux":
            try:
                with open("/proc/cpuinfo", "r") as f:
                    for line in f:
                        if line.startswith("model name"):
                            cpu_name = line.split(":", 1)[1].strip()
                            break
            except (FileNotFoundError, IndexError):
                pass
        elif system == "Darwin":
            try:
                out = subprocess.run(
                    ["sysctl", "-n", "machdep.cpu.brand_string"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                brand = out.stdout.strip()
                if brand:
                    cpu_name = brand
            except (OSError, subprocess.SubprocessError):
                pass

    if not cpu_name:
        cpu_name = "unknown"

    cores = os.cpu_count() or 1
    return cpu_name, cores


def _detect_ram() -> float:
    """Detect total system RAM in GB.

    Returns:
        Total RAM in gigabytes.
    """
    try:
        import psutil
        return psutil.virtual_memory().total / (1024 ** 3)
    except ImportError:
        # Fallback: try reading /proc/meminfo on Linux
        try:
            with open("/proc/meminfo", "r") as f:
                for line in f:
                    if line.startswith("MemTotal"):
                        kb = int(line.split()[1])
                        return kb / (1024 ** 2)
        except (FileNotFoundError, ValueError):
            pass
    return 0.0


def _detect_gpu() -> Optional[GPUInfo]:
    """Detect NVIDIA GPU via pynvml if available.

    Returns:
        GPUInfo if an NVIDIA GPU is found, None otherwise.
    """
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            import pynvml
        pynvml.nvmlInit()
        driver_version = pynvml.nvmlSystemGetDriverVersion()
        if isinstance(driver_version, bytes):
            driver_version = driver_version.decode("utf-8")
        device_count = pynvml.nvmlDeviceGetCount()
        if device_count > 0:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8")
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            pynvml.nvmlShutdown()
            return GPUInfo(
                name=name,
                memory_total_mb=mem.total / (1024 ** 2),
                driver_version=driver_version,
            )
        pynvml.nvmlShutdown()
    except Exception:
        pass
    return None


def detect_hardware() -> HardwareInfo:
    """Detect all hardware information.

    Returns:
        HardwareInfo with OS, CPU, RAM, and GPU data.
    """
    os_name, os_version = _detect_os()
    cpu_name, cpu_cores = _detect_cpu()
    ram_gb = _detect_ram()
    gpu = _detect_gpu()

    return HardwareInfo(
        os_name=os_name,
        os_version=os_version,
        cpu_name=cpu_name,
        cpu_cores=cpu_cores,
        ram_total_gb=ram_gb,
        gpu=gpu,
    )
