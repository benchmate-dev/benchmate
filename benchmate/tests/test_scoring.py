"""Tests for the real quality-evaluation logic in runner.

Covers smart math-answer extraction/comparison and code execution.
"""

from benchmate.runner import (
    _extract_math_answer,
    _normalize_answer,
    _evaluate_logic_math,
    _evaluate_code,
)


# --- math answer extraction ------------------------------------------------ #

def test_extract_answer_phrase():
    assert _extract_math_answer("After thinking, the answer is 9.") == "9"


def test_extract_last_number_fallback():
    assert _extract_math_answer("Step 1: 17 sheep. Final count: 9") == "9"


def test_normalize_strips_currency_and_case():
    assert _normalize_answer("$5 Cents") == "5 cents"
    assert _normalize_answer("0.05") == "0.05"


# --- logic/math evaluation ------------------------------------------------- #

def test_logic_math_pass_on_final_answer():
    resp = "All but 9 ran away, so the answer is 9."
    assert _evaluate_logic_math(resp, ["9"]) is True


def test_logic_math_fail_on_wrong_answer():
    resp = "The answer is 8 sheep."
    assert _evaluate_logic_math(resp, ["9"]) is False


def test_logic_math_cents_variants():
    resp = "Therefore the ball costs 0.05"
    assert _evaluate_logic_math(resp, ["0.05", "5 cents", "5¢"]) is True


# --- code evaluation (real subprocess execution) --------------------------- #

PALINDROME_PROMPT = "Write a Python function that checks if a string is a palindrome."


def test_code_eval_passes_for_correct_code():
    resp = (
        "Here you go:\n\n```python\n"
        "def is_palindrome(s):\n    return s == s[::-1]\n"
        "```\n"
    )
    passed, _ = _evaluate_code(resp, PALINDROME_PROMPT)
    assert passed is True


def test_code_eval_fails_for_wrong_code():
    resp = (
        "```python\n"
        "def is_palindrome(s):\n    return False\n"
        "```\n"
    )
    passed, _ = _evaluate_code(resp, PALINDROME_PROMPT)
    assert passed is False


def test_code_eval_fails_for_unknown_prompt():
    passed, detail = _evaluate_code("```python\nx=1\n```", "some other prompt")
    assert passed is False
