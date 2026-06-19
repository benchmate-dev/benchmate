"""Tests for hardware info serialization."""

from benchmate.hardware import HardwareInfo, GPUInfo


def test_to_dict_without_gpu():
    hw = HardwareInfo(
        os_name="Ubuntu",
        os_version="22.04",
        cpu_name="AMD Ryzen 7",
        cpu_cores=16,
        ram_total_gb=31.999,
    )
    d = hw.to_dict()
    assert d["os"] == "Ubuntu 22.04"
    assert d["cpu"] == "AMD Ryzen 7"
    assert d["cpu_cores"] == 16
    assert d["ram_total_gb"] == 32.0
    assert d["gpu"] is None


def test_to_dict_with_gpu():
    hw = HardwareInfo(
        os_name="Ubuntu",
        os_version="22.04",
        cpu_name="AMD Ryzen 7",
        cpu_cores=16,
        ram_total_gb=32.0,
        gpu=GPUInfo(name="RTX 3080", memory_total_mb=10240.4, driver_version="535"),
    )
    d = hw.to_dict()
    assert d["gpu"]["name"] == "RTX 3080"
    assert d["gpu"]["memory_total_mb"] == 10240.4
    assert d["gpu"]["driver_version"] == "535"
