"""Tests for submitter._transform_for_api payload shaping."""

from benchmate.submitter import _transform_for_api


def _full_result():
    return {
        "model": "llama3",
        "quantization": "Q4_K_M",
        "hardware": {
            "cpu": "AMD Ryzen 7",
            "os": "Ubuntu 22.04",
            "ram_total_gb": 32.0,
            "gpu": {"name": "RTX 3080", "memory_total_mb": 10240.0},
        },
        "summary": {
            "avg_tokens_per_sec": 42.5,
            "avg_ttft_sec": 0.312,
            "accuracy_percent": 70.0,
            "quality_passed": 7,
            "quality_total": 10,
        },
        "resource_usage": {
            "ram_peak_mb": 6000.0,
            "ram_used_mb": 2048.0,
        },
    }


def test_basic_fields_mapped():
    payload = _transform_for_api(_full_result(), "alice")
    assert payload["model"] == "llama3"
    assert payload["quantization"] == "Q4_K_M"
    assert payload["submitter_name"] == "alice"
    assert payload["hardware"]["gpu"] == "RTX 3080"
    assert payload["hardware"]["vram_gb"] == 10.0


def test_metrics_include_quality_and_ttft_ms():
    payload = _transform_for_api(_full_result(), "alice")
    m = payload["metrics"]
    assert m["tokens_per_sec"] == 42.5
    assert m["time_to_first_token_ms"] == 312.0
    assert m["quality_score"] == 70.0
    # ram_used_gb should come from the delta (ram_used_mb), not peak.
    assert m["ram_used_gb"] == 2.0


def test_ram_falls_back_to_peak_when_no_delta():
    result = _full_result()
    del result["resource_usage"]["ram_used_mb"]
    payload = _transform_for_api(result, "anon")
    # 6000 MB / 1024 = 5.86 GB
    assert payload["metrics"]["ram_used_gb"] == 5.86


def test_handles_missing_gpu_and_summary():
    result = {
        "model": "phi3",
        "hardware": {"cpu": "Intel i5", "os": "Windows", "ram_total_gb": 16.0, "gpu": None},
        "summary": {},
        "resource_usage": {},
    }
    payload = _transform_for_api(result, "")
    assert payload["hardware"]["gpu"] is None
    assert payload["hardware"]["vram_gb"] is None
    assert payload["metrics"]["tokens_per_sec"] is None
    assert payload["metrics"]["quality_score"] is None
    assert payload["metrics"]["ram_used_gb"] is None
