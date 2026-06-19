"""Benchmark runner module for Benchmate CLI.

Runs LLM benchmarks against Ollama API and collects all metrics.
Uses Ollama's native eval_count / eval_duration for accurate tok/s.
"""

import time
import json
import os
import re
import subprocess
import textwrap
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Optional

import requests

from benchmate.hardware import HardwareInfo, detect_hardware
from benchmate.metrics import ResourceMonitor

# Reasonable sanity bounds for tokens/sec
MAX_REASONABLE_TPS = 1000
MIN_REASONABLE_TPS = 0.1


@dataclass
class GenerationResult:
    """Result of a single streaming generation from Ollama."""
    text: str
    ttft_sec: float
    ttft_raw: float
    eval_count: int
    eval_duration_sec: float
    prompt_eval_count: int
    prompt_eval_duration_sec: float
    tokens_per_sec: float

    def to_dict(self) -> dict:
        """Serialize to a dictionary."""
        d = asdict(self)
        d.pop("ttft_raw", None)
        return d


# Speed test prompts of varying lengths
SPEED_PROMPTS = [
    "Hello, how are you?",
    "Explain what a neural network is in two sentences.",
    "Write a short poem about artificial intelligence and the future of technology.",
    "Describe the process of photosynthesis in detail, including the light-dependent reactions, "
    "the Calvin cycle, and how glucose is produced. Include the role of chlorophyll and water molecules.",
    "You are a software architect. Design a microservices architecture for an e-commerce platform. "
    "Consider the following requirements: user authentication, product catalog with search, shopping cart, "
    "payment processing, order management, inventory tracking, and notification system. For each service, "
    "describe its responsibilities, API endpoints, database choice, and how it communicates with other services. "
    "Also discuss deployment strategy, monitoring, and scaling considerations.",
]

# Quality test prompts (5 logic/math, 5 coding)
QUALITY_PROMPTS = [
    # Logic / Math
    {
        "category": "logic_math",
        "prompt": "A farmer has 17 sheep. All but 9 run away. How many sheep does the farmer have left?",
        "expected_keywords": ["9"],
    },
    {
        "category": "logic_math",
        "prompt": "If you have a 3-gallon jug and a 5-gallon jug, how can you measure exactly 4 gallons?",
        "expected_keywords": ["4"],
    },
    {
        "category": "logic_math",
        "prompt": "What is the next number in this sequence: 2, 6, 12, 20, 30, ?",
        "expected_keywords": ["42"],
    },
    {
        "category": "logic_math",
        "prompt": "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?",
        "expected_keywords": ["0.05", "5 cents", "5¢"],
    },
    {
        "category": "logic_math",
        "prompt": "If it takes 5 machines 5 minutes to make 5 widgets, how long would it take 100 machines to make 100 widgets?",
        "expected_keywords": ["5 minutes", "5 min"],
    },
    # Code
    {
        "category": "code",
        "prompt": "Write a Python function that checks if a string is a palindrome.",
        "expected_keywords": ["def", "palindrome", "[::-1]"],
    },
    {
        "category": "code",
        "prompt": "Write a Python function that finds the longest common subsequence of two strings.",
        "expected_keywords": ["def", "lcs", "dynamic"],
    },
    {
        "category": "code",
        "prompt": "Write a Python function to flatten a nested list.",
        "expected_keywords": ["def", "flatten", "isinstance"],
    },
    {
        "category": "code",
        "prompt": "Write a Python function that implements binary search on a sorted array.",
        "expected_keywords": ["def", "binary_search", "mid"],
    },
    {
        "category": "code",
        "prompt": "Write a Python function that detects cycles in a linked list (Floyd's algorithm).",
        "expected_keywords": ["def", "slow", "fast"],
    },
]


# --------------------------------------------------------------------------- #
#  Quality evaluation helpers                                                  #
# --------------------------------------------------------------------------- #

def _extract_math_answer(text: str) -> str:
    """Extract the final numerical/text answer from a model response.

    Tries several heuristics in order:
    1.  Patterns like ``the answer is X``, ``= X``, ``so X``
    2.  The last number (int or float) in the text
    3.  The last non-empty line as a fallback
    """
    t = text.strip()

    # Pattern 1 — explicit answer phrases
    patterns = [
        r"(?:the\s+)?answer\s+(?:is\s+|=)\s*(.+?)(?:[.,;]?\s*$)",
        r"(?:so|thus|therefore|equals?)\s+(.+?)(?:[.,;]?\s*$)",
        r"(?:result|total)\s+(?:is\s+|=)\s*(.+?)(?:[.,;]?\s*$)",
    ]
    for pat in patterns:
        m = re.search(pat, t, re.IGNORECASE)
        if m:
            return m.group(1).strip()

    # Pattern 2 — last number in the text (handles $, commas, %)
    numbers = re.findall(r"\$?\d[\d,]*\.?\d*%?", t)
    if numbers:
        return numbers[-1].strip()

    # Pattern 3 — last non-empty line
    lines = [l.strip() for l in t.splitlines() if l.strip()]
    return lines[-1] if lines else t


def _normalize_answer(s: str) -> str:
    """Normalize an answer string for comparison."""
    s = s.lower().strip()
    s = s.replace("$", "").replace(",", "").replace("\u00a0", " ")
    s = re.sub(r"\s+", " ", s)
    return s


def _evaluate_logic_math(response: str, expected_keywords: list[str]) -> bool:
    """Return True if the *final answer* in *response* matches any keyword."""
    extracted = _extract_math_answer(response)
    norm_extracted = _normalize_answer(extracted)
    for kw in expected_keywords:
        if _normalize_answer(kw) in norm_extracted or norm_extracted in _normalize_answer(kw):
            return True
    return False


# --------------------------------------------------------------------------- #
#  Code execution (isolated subprocess)                                        #
# --------------------------------------------------------------------------- #

CODE_TIMEOUT = 5  # seconds

# For each code prompt, provide 2-3 concrete test assertions.
# The tests reference a function the model is expected to define.
CODE_TESTS: dict[str, list[str]] = {
    "Write a Python function that checks if a string is a palindrome.":
        [
            "assert is_palindrome('madam') == True",
            "assert is_palindrome('racecar') == True",
            "assert is_palindrome('hello') == False",
            "assert is_palindrome('A man a plan a canal Panama'.replace(' ', '').lower()) == True",
        ],
    "Write a Python function that finds the longest common subsequence of two strings.":
        [
            "assert longest_common_subsequence('abcde', 'ace') == 3",
            "assert longest_common_subsequence('abc', 'abc') == 3",
            "assert longest_common_subsequence('abc', 'def') == 0",
        ],
    "Write a Python function to flatten a nested list.":
        [
            "assert flatten([1, [2, 3], [4, [5, 6]]]) == [1, 2, 3, 4, 5, 6]",
            "assert flatten([]) == []",
            "assert flatten([[[[1]]]]) == [1]",
        ],
    "Write a Python function that implements binary search on a sorted array.":
        [
            "assert binary_search([1, 2, 3, 4, 5], 3) == 2",
            "assert binary_search([1, 2, 3, 4, 5], 1) == 0",
            "assert binary_search([1, 2, 3, 4, 5], 6) == -1",
        ],
    "Write a Python function that detects cycles in a linked list (Floyd's algorithm).":
        [
            # Build a linked list with a cycle: 1->2->3->4->back to 2
            "class ListNode:\n    def __init__(self, val=0, next=None):\n        self.val = val\n        self.next = next",
            "a=ListNode(1); b=ListNode(2); c=ListNode(3); d=ListNode(4)\n"
            "a.next=b; b.next=c; c.next=d; d.next=b\n"
            "assert has_cycle(a) == True",
            "a=ListNode(1); b=ListNode(2); c=ListNode(3)\n"
            "a.next=b; b.next=c\n"
            "assert has_cycle(a) == False",
        ],
}


def _extract_code_block(text: str) -> str:
    """Extract a Python code block from the model response.

    Looks for ```python ... ``` blocks first; falls back to the entire text.
    """
    pattern = r"```python\s*\n(.*?)```"
    matches = re.findall(pattern, text, re.DOTALL)
    if matches:
        return matches[0].strip()
    # Fallback: try generic ``` blocks
    generic = r"```\w*\s*\n(.*?)```"
    matches = re.findall(generic, text, re.DOTALL)
    if matches:
        return matches[0].strip()
    return text.strip()


def _run_code_test(code: str, test_lines: list[str]) -> tuple[bool, str]:
    """Execute *code* + *test_lines* in an isolated subprocess.

    Returns (passed: bool, detail: str).
    """
    script = code + "\n\n" + "\n".join(test_lines)
    try:
        proc = subprocess.run(
            ["python3", "-c", script],
            capture_output=True,
            text=True,
            timeout=CODE_TIMEOUT,
        )
        if proc.returncode == 0:
            return True, "All tests passed"
        detail = (proc.stderr or proc.stdout).strip()
        # Truncate long output
        if len(detail) > 500:
            detail = detail[:500] + "..."
        return False, detail
    except subprocess.TimeoutExpired:
        return False, f"Timed out after {CODE_TIMEOUT}s"
    except Exception as e:
        return False, f"Execution error: {e}"


def _evaluate_code(response: str, prompt: str) -> tuple[bool, str]:
    """Extract code from *response*, run tests, return (passed, detail)."""
    test_lines = CODE_TESTS.get(prompt, [])
    if not test_lines:
        return False, "No tests defined for this prompt"

    code = _extract_code_block(response)
    return _run_code_test(code, test_lines)


def _get_model_info(model: str, base_url: str = "http://localhost:11434") -> dict:
    """Fetch model metadata from Ollama (quantization, family, param size).

    Best-effort: returns a dict with ``quantization``/``family``/
    ``parameter_size`` (any may be ``None``) and never raises.
    """
    info = {"quantization": None, "family": None, "parameter_size": None}
    try:
        resp = requests.post(
            f"{base_url}/api/show", json={"name": model}, timeout=10
        )
        resp.raise_for_status()
        details = resp.json().get("details", {}) or {}
        info["quantization"] = details.get("quantization_level")
        info["family"] = details.get("family")
        info["parameter_size"] = details.get("parameter_size")
    except (requests.RequestException, ValueError):
        pass
    return info


def _check_ollama(model: str) -> bool:
    """Verify that Ollama is running and the model is available.

    Args:
        model: Model name to check.

    Returns:
        True if the model is available.

    Raises:
        ConnectionError: If Ollama is not reachable.
        ValueError: If the model is not found.
    """
    base = "http://localhost:11434"

    try:
        resp = requests.get(f"{base}/api/tags", timeout=5)
        resp.raise_for_status()
    except requests.ConnectionError:
        raise ConnectionError(
            "Ollama not found. Install it from https://ollama.com "
            "and run 'ollama serve'"
        )
    except requests.RequestException as e:
        raise ConnectionError(f"Ollama not found. Install it from https://ollama.com "
                              f"and run 'ollama serve' (details: {e})")

    data = resp.json()
    available_models = [m.get("name", "") for m in data.get("models", [])]

    model_found = any(
        m == model or m.startswith(f"{model}:") or m == f"{model}:latest"
        for m in available_models
    )

    if not model_found:
        raise ValueError(
            f"Model '{model}' not found in Ollama. "
            f"Available models: {', '.join(available_models) or '(none)'}\n"
            f"Pull it with: ollama pull {model}"
        )

    return True


def _generate_streaming(
    model: str,
    prompt: str,
    base_url: str = "http://localhost:11434",
) -> GenerationResult:
    """Generate text via Ollama streaming API with accurate timing.

    TTFT is measured as wall-clock time from request start to the first
    non-empty ``response`` chunk.  tok/s uses Ollama's own ``eval_count``
    and ``eval_duration`` (nanoseconds) from the final ``done`` chunk.

    Args:
        model: Ollama model name.
        prompt: The prompt text.
        base_url: Ollama API base URL.

    Returns:
        GenerationResult with all measured metrics.
    """
    full_text = ""
    ttft: Optional[float] = None
    eval_count = 0
    eval_duration_ns = 0
    prompt_eval_count = 0
    prompt_eval_duration_ns = 0

    # Start the timer BEFORE the HTTP request so we capture connection +
    # server processing + first-token latency.
    t_start = time.perf_counter()

    resp = requests.post(
        f"{base_url}/api/generate",
        json={"model": model, "prompt": prompt, "stream": True},
        stream=True,
        timeout=120,
    )
    resp.raise_for_status()

    for line in resp.iter_lines():
        if not line:
            continue
        chunk = json.loads(line)

        token = chunk.get("response", "")
        if token and ttft is None:
            ttft = time.perf_counter() - t_start
        full_text += token

        if chunk.get("done", False):
            eval_count = chunk.get("eval_count", 0)
            eval_duration_ns = chunk.get("eval_duration", 0)
            prompt_eval_count = chunk.get("prompt_eval_count", 0)
            prompt_eval_duration_ns = chunk.get("prompt_eval_duration", 0)
            break

    if ttft is None:
        ttft = time.perf_counter() - t_start

    # Convert Ollama nanosecond durations to seconds
    eval_duration_sec = eval_duration_ns / 1e9
    prompt_eval_duration_sec = prompt_eval_duration_ns / 1e9

    # Calculate tok/s from Ollama's native eval data
    if eval_duration_sec > 0 and eval_count > 0:
        tokens_per_sec = eval_count / eval_duration_sec
    else:
        tokens_per_sec = 0.0

    return GenerationResult(
        text=full_text,
        ttft_sec=round(ttft, 4),
        ttft_raw=ttft,
        eval_count=eval_count,
        eval_duration_sec=round(eval_duration_sec, 4),
        prompt_eval_count=prompt_eval_count,
        prompt_eval_duration_sec=round(prompt_eval_duration_sec, 4),
        tokens_per_sec=round(tokens_per_sec, 2),
    )


def _check_tps_sanity(tps: float, model: str) -> Optional[str]:
    """Check if a tokens/sec value is within reasonable bounds.

    Args:
        tps: Measured tokens per second.
        model: Model name (for the warning message).

    Returns:
        A warning string if the value looks wrong, None otherwise.
    """
    if tps > MAX_REASONABLE_TPS:
        return (
            f"WARNING: {tps:.1f} tok/s for '{model}' exceeds {MAX_REASONABLE_TPS} tok/s — "
            f"this is likely a measurement error"
        )
    if 0 < tps < MIN_REASONABLE_TPS:
        return (
            f"WARNING: {tps:.4f} tok/s for '{model}' is suspiciously low — "
            f"check if the model loaded correctly"
        )
    return None


def run_benchmark(
    model: str,
    on_hw=None,
    on_progress=None,
) -> dict:
    """Run the full benchmark suite on a given model.

    Args:
        model: Ollama model name.
        on_hw: Optional callback(hardware_info) called after detection.
        on_progress: Optional callback(task_id, completed, total, detail)
            called after each prompt.  *task_id* is ``"speed"`` or ``"quality"``.

    Returns:
        Dictionary with all benchmark results.
    """
    def _emit(task, done, total, detail=""):
        if on_progress:
            on_progress(task, done, total, detail)

    _quiet = on_hw is not None or on_progress is not None

    if not _quiet:
        print(f"[*] Detecting hardware...")
    hw = detect_hardware()
    if on_hw:
        on_hw(hw)
    elif not _quiet:
        print(f"    OS: {hw.os_name} {hw.os_version}")
        print(f"    CPU: {hw.cpu_name} ({hw.cpu_cores} cores)")
        print(f"    RAM: {hw.ram_total_gb:.1f} GB")
        if hw.gpu:
            print(f"    GPU: {hw.gpu.name} ({hw.gpu.memory_total_mb:.0f} MB)")
        else:
            print(f"    GPU: not detected (CPU-only)")

    if not _quiet:
        print(f"\n[*] Checking Ollama and model '{model}'...")
    try:
        _check_ollama(model)
    except (ConnectionError, ValueError) as e:
        if not _quiet:
            print(f"[!] Error: {e}")
        raise SystemExit(1)
    if not _quiet:
        print(f"    Model found and ready.")

    model_info = _get_model_info(model)

    # --- Speed benchmarks ---
    if not _quiet:
        print(f"\n[*] Running speed benchmarks ({len(SPEED_PROMPTS)} prompts)...")
    speed_results = []
    monitor = ResourceMonitor(interval=0.05)
    monitor.start()

    for i, prompt in enumerate(SPEED_PROMPTS):
        detail = f"Prompt {i+1}/{len(SPEED_PROMPTS)} ({len(prompt)} chars)"
        _emit("speed", i, len(SPEED_PROMPTS), detail)
        try:
            gen = _generate_streaming(model, prompt)

            # Sanity check
            warning = _check_tps_sanity(gen.tokens_per_sec, model)
            if warning and not _quiet:
                print(f"\n      {warning}")

            speed_results.append({
                "prompt_length": len(prompt),
                "output_length": len(gen.text),
                "time_to_first_token_sec": gen.ttft_sec,
                "tokens_per_sec": gen.tokens_per_sec,
                "eval_count": gen.eval_count,
                "eval_duration_sec": gen.eval_duration_sec,
                "prompt_eval_count": gen.prompt_eval_count,
                "prompt_eval_duration_sec": gen.prompt_eval_duration_sec,
            })

            if not _quiet:
                print(
                    f"TTFT={gen.ttft_sec:.3f}s (raw={gen.ttft_raw:.6f})  "
                    f"{gen.eval_count} tokens in {gen.eval_duration_sec:.2f}s  "
                    f"= {gen.tokens_per_sec:.1f} tok/s"
                )
            _emit("speed", i + 1, len(SPEED_PROMPTS),
                  f"{gen.tokens_per_sec:.1f} tok/s | TTFT {gen.ttft_sec:.3f}s")
        except requests.Timeout:
            if not _quiet:
                print("Skipped (timeout)")
            speed_results.append({
                "prompt_length": len(prompt),
                "error": "Skipped (timeout)",
            })
            _emit("speed", i + 1, len(SPEED_PROMPTS), "Skipped (timeout)")
        except requests.RequestException as e:
            if not _quiet:
                print(f"ERROR: {e}")
            speed_results.append({
                "prompt_length": len(prompt),
                "error": str(e),
            })
            _emit("speed", i + 1, len(SPEED_PROMPTS), f"ERROR: {e}")

    resource_usage = monitor.stop()

    # --- Quality benchmarks ---
    if not _quiet:
        print(f"\n[*] Running quality benchmarks ({len(QUALITY_PROMPTS)} prompts)...")
    quality_results = []

    for i, item in enumerate(QUALITY_PROMPTS):
        cat = item["category"]
        prompt = item["prompt"]
        detail = f"[{cat}] {prompt[:50]}..."
        _emit("quality", i, len(QUALITY_PROMPTS), detail)
        try:
            gen = _generate_streaming(model, prompt)

            # --- Evaluate the response ---
            passed = False
            eval_detail = ""
            if cat == "logic_math":
                passed = _evaluate_logic_math(gen.text, item["expected_keywords"])
                extracted = _extract_math_answer(gen.text)
                eval_detail = f"extracted={extracted!r}"
            elif cat == "code":
                passed, eval_detail = _evaluate_code(gen.text, prompt)

            quality_results.append({
                "category": cat,
                "prompt": prompt,
                "response": gen.text,
                "expected_keywords": item["expected_keywords"],
                "passed": passed,
                "eval_detail": eval_detail,
                "time_to_first_token_sec": gen.ttft_sec,
                "tokens_per_sec": gen.tokens_per_sec,
                "eval_count": gen.eval_count,
                "eval_duration_sec": gen.eval_duration_sec,
            })
            status = "[green]PASS[/green]" if passed else "[red]FAIL[/red]"
            if not _quiet:
                print(f"OK ({gen.eval_count} tokens, {gen.tokens_per_sec:.1f} tok/s) [{status}] {eval_detail}")
            _emit("quality", i + 1, len(QUALITY_PROMPTS),
                  f"{'PASS' if passed else 'FAIL'} | {gen.tokens_per_sec:.1f} tok/s")
        except requests.Timeout:
            if not _quiet:
                print("Skipped (timeout)")
            quality_results.append({
                "category": cat,
                "prompt": prompt,
                "error": "Skipped (timeout)",
                "expected_keywords": item["expected_keywords"],
                "passed": False,
                "eval_detail": "timeout",
            })
            _emit("quality", i + 1, len(QUALITY_PROMPTS), "Skipped (timeout)")
        except requests.RequestException as e:
            if not _quiet:
                print(f"ERROR: {e}")
            quality_results.append({
                "category": cat,
                "prompt": prompt,
                "error": str(e),
                "expected_keywords": item["expected_keywords"],
                "passed": False,
                "eval_detail": str(e),
            })
            _emit("quality", i + 1, len(QUALITY_PROMPTS), f"ERROR: {e}")

    # --- Compile results ---
    result = {
        "model": model,
        "quantization": model_info.get("quantization"),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "hardware": hw.to_dict(),
        "speed_benchmarks": speed_results,
        "quality_benchmarks": quality_results,
        "resource_usage": resource_usage.to_dict(),
    }

    # Summary stats
    valid_speed = [s for s in speed_results if "tokens_per_sec" in s]

    # Quality accuracy
    evaluated = [q for q in quality_results if "passed" in q]
    passed_count = sum(1 for q in evaluated if q["passed"])
    accuracy_pct = round(100.0 * passed_count / len(evaluated), 1) if evaluated else 0.0

    # TTFT: exclude the first (cold-start) measurement
    warm_speed = valid_speed[1:] if len(valid_speed) > 1 else valid_speed
    cold_start_ttft = valid_speed[0]["time_to_first_token_sec"] if valid_speed else None

    if valid_speed:
        result["summary"] = {
            "avg_tokens_per_sec": round(
                sum(s["tokens_per_sec"] for s in valid_speed) / len(valid_speed), 2
            ),
            "avg_ttft_sec": round(
                sum(s["time_to_first_token_sec"] for s in warm_speed) / len(warm_speed), 4
            ),
            "cold_start_ttft_sec": cold_start_ttft,
            "total_eval_tokens": sum(s.get("eval_count", 0) for s in valid_speed),
            "accuracy_percent": accuracy_pct,
            "quality_passed": passed_count,
            "quality_total": len(evaluated),
        }

    return result


def save_result(result: dict, model: str) -> str:
    """Save benchmark result to a JSON file.

    Args:
        result: The benchmark result dictionary.
        model: Model name (used in filename).

    Returns:
        Path to the saved JSON file.
    """
    os.makedirs("results", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_model = model.replace("/", "_").replace(":", "_")
    filename = f"results/{timestamp}_{safe_model}.json"

    with open(filename, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    return filename
