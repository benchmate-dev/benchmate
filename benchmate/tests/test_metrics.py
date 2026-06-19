"""Tests for ResourceUsage serialization (RAM delta)."""

from benchmate.metrics import ResourceUsage


def test_ram_used_is_delta_above_baseline():
    usage = ResourceUsage(
        ram_avg_mb=5000.0,
        ram_peak_mb=6000.0,
        ram_baseline_mb=4000.0,
    )
    d = usage.to_dict()
    assert d["ram_used_mb"] == 2000.0
    assert d["ram_peak_mb"] == 6000.0
    assert d["ram_baseline_mb"] == 4000.0


def test_ram_used_never_negative():
    usage = ResourceUsage(
        ram_avg_mb=3000.0,
        ram_peak_mb=3000.0,
        ram_baseline_mb=5000.0,  # baseline higher than peak (noise)
    )
    assert usage.to_dict()["ram_used_mb"] == 0.0


def test_vram_delta_present_when_vram_measured():
    usage = ResourceUsage(
        ram_avg_mb=1.0,
        ram_peak_mb=1.0,
        ram_baseline_mb=1.0,
        vram_avg_mb=7000.0,
        vram_peak_mb=8000.0,
        vram_baseline_mb=500.0,
    )
    d = usage.to_dict()
    assert d["vram_used_mb"] == 7500.0


def test_vram_absent_when_not_measured():
    usage = ResourceUsage(ram_avg_mb=1.0, ram_peak_mb=1.0, ram_baseline_mb=1.0)
    d = usage.to_dict()
    assert "vram_used_mb" not in d
    assert "vram_peak_mb" not in d
