"""Submitter module for Benchmate CLI.

Handles submitting benchmark results to a remote server,
with consent confirmation and a pending-queue for offline retry.
"""

import json
import os
import glob
from datetime import datetime, timezone
from typing import Optional

import requests

DEFAULT_API_URL = "http://localhost:3000/api/submit"
PENDING_DIR = "results/pending"
TIMEOUT_SECONDS = 10


def _get_api_url() -> str:
    """Read the submission API URL from the environment.

    Returns:
        API endpoint URL from BENCHMATE_API_URL or the default.
    """
    return os.environ.get("BENCHMATE_API_URL", DEFAULT_API_URL)


def _get_api_key() -> Optional[str]:
    """Read the optional API key from the environment.

    When set, it is sent as the ``x-api-key`` header so the server can
    attribute the submission to an account and mark it ``verified``.
    """
    key = os.environ.get("BENCHMATE_API_KEY", "").strip()
    return key or None


def _save_to_pending(data: dict) -> str:
    """Persist a result to the local pending queue for later retry.

    Args:
        data: The benchmark result dictionary (with optional submitter_name).

    Returns:
        Path to the saved pending file.
    """
    os.makedirs(PENDING_DIR, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    model = data.get("model", "unknown").replace("/", "_").replace(":", "_")
    filename = f"{PENDING_DIR}/{ts}_{model}.json"

    with open(filename, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    return filename


def _send_to_server(data: dict, api_url: str) -> bool:
    """POST result JSON to the server.

    Args:
        data: The payload to send.
        api_url: The server endpoint.

    Returns:
        True if the server responded with 2xx.
    """
    headers = {"Content-Type": "application/json"}
    api_key = _get_api_key()
    if api_key:
        headers["x-api-key"] = api_key

    resp = requests.post(
        api_url,
        json=data,
        timeout=TIMEOUT_SECONDS,
        headers=headers,
    )
    resp.raise_for_status()
    return True


def ask_consent() -> bool:
    """Prompt the user for consent to publish results publicly.

    Returns:
        True if the user agreed, False otherwise.
    """
    print()
    print("This will publish your benchmark results to a public leaderboard.")
    print("The data includes: model name, hardware info, and benchmark scores.")
    print()
    answer = input("Do you consent to publish? [y/N] ").strip().lower()
    return answer in ("y", "yes")


def ask_submitter_name() -> Optional[str]:
    """Optionally ask for a display name.

    Returns:
        The name string, or None for anonymous submission.
    """
    name = input("Enter a display name (leave blank for anonymous): ").strip()
    return name if name else None


def _transform_for_api(result: dict, submitter_name: str) -> dict:
    """Transform a full benchmark result into the flat API payload format.

    Args:
        result: The full benchmark result JSON loaded from file.
        submitter_name: Display name for the submitter.

    Returns:
        A flat dict matching the server's expected schema.
    """
    hw = result.get("hardware", {})
    gpu = hw.get("gpu")
    summary = result.get("summary", {})
    resource = result.get("resource_usage", {})

    return {
        "model": result.get("model", "unknown"),
        "quantization": result.get("quantization"),
        "hardware": {
            "cpu": hw.get("cpu"),
            "gpu": gpu.get("name") if isinstance(gpu, dict) else None,
            "os": hw.get("os"),
            "ram_gb": hw.get("ram_total_gb"),
            "vram_gb": round(gpu["memory_total_mb"] / 1024, 2)
            if isinstance(gpu, dict) and gpu.get("memory_total_mb")
            else None,
        },
        "metrics": {
            "tokens_per_sec": summary.get("avg_tokens_per_sec"),
            "time_to_first_token_ms": round(summary["avg_ttft_sec"] * 1000, 1)
            if summary.get("avg_ttft_sec") is not None
            else None,
            "ram_used_gb": round(resource["ram_used_mb"] / 1024, 2)
            if resource.get("ram_used_mb") is not None
            else (
                round(resource["ram_peak_mb"] / 1024, 2)
                if resource.get("ram_peak_mb") is not None
                else None
            ),
            # Quality score = accuracy from the real evaluation (code execution
            # + answer extraction) computed by the runner.
            "quality_score": summary.get("accuracy_percent"),
        },
        "submitter_name": submitter_name,
    }


def flush_pending(api_url: str) -> int:
    """Try to resend all files in the pending queue.

    Args:
        api_url: The server endpoint.

    Returns:
        Number of successfully sent items.
    """
    if not os.path.isdir(PENDING_DIR):
        return 0

    files = sorted(glob.glob(os.path.join(PENDING_DIR, "*.json")))
    if not files:
        return 0

    sent = 0
    remaining = []
    for filepath in files:
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError):
            # Corrupt file — remove it
            try:
                os.remove(filepath)
            except OSError:
                pass
            continue

        try:
            payload = _transform_for_api(data, data.get("_submitter_name", data.get("submitter_name", "anonymous")))
            _send_to_server(payload, api_url)
            sent += 1
            os.remove(filepath)
        except Exception:
            remaining.append(filepath)

    return sent


def submit_result(filepath: str, server: Optional[str] = None) -> bool:
    """Main entry point: load a result file, ask consent, send or queue.

    Also flushes any previously queued pending results on every run.

    Args:
        filepath: Path to the benchmark JSON file.
        server: Optional API URL that overrides ``BENCHMATE_API_URL``.

    Returns:
        True if the primary result was sent successfully.
    """
    api_url = server or _get_api_url()

    # --- Step 1: flush pending queue ---
    print(f"[*] Checking for pending submissions...")
    flushed = flush_pending(api_url)
    if flushed:
        print(f"    Flushed {flushed} pending result(s) to server.")
    else:
        print(f"    No pending results.")

    # --- Step 2: load the file ---
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"[!] File not found: {filepath}")
        return False
    except json.JSONDecodeError as e:
        print(f"[!] Invalid JSON: {e}")
        return False

    # --- Step 3: consent ---
    print()
    print(f"  Model:     {data.get('model', 'unknown')}")
    print(f"  Timestamp: {data.get('timestamp', 'unknown')}")
    summary = data.get("summary", {})
    if summary:
        print(f"  Avg tok/s: {summary.get('avg_tokens_per_sec', 'N/A')}")
        print(f"  Avg TTFT:  {summary.get('avg_ttft_sec', 'N/A')}s")
        if "accuracy_percent" in summary:
            print(f"  Accuracy:  {summary['accuracy_percent']}%")
    if _get_api_key():
        print("  (API key detected — this submission will be verified)")

    if not ask_consent():
        print("[*] Submission cancelled by user.")
        return False

    # --- Step 5: send ---
    name = ask_submitter_name()
    submitter_name = name or "anonymous"
    payload = _transform_for_api(data, submitter_name)

    print(f"\n[*] Submitting to {api_url} ...")
    try:
        _send_to_server(payload, api_url)
        print("[+] Submitted successfully!")
        return True
    except requests.ConnectionError:
        print("[!] Could not reach the server. Your result was saved locally and will be retried later.")
    except requests.Timeout:
        print("[!] Could not reach the server. Your result was saved locally and will be retried later.")
    except requests.HTTPError:
        print("[!] Server error. Your result was saved locally and will be retried later.")
    except requests.RequestException:
        print("[!] Could not reach the server. Your result was saved locally and will be retried later.")

    # --- Step 6: save to pending on failure ---
    data["_submitter_name"] = submitter_name
    pending_path = _save_to_pending(data)
    print(f"[*] Result saved to pending queue: {pending_path}")
    print("    It will be retried on the next `benchmate submit` run.")
    return False
