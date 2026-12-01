"""Unit tests for verifier.py. Requires sympy (pip install -r requirements-builder3.txt)."""
import sys
import types

import pytest
import sympy as sp

import verifier
from verifier import check_step, parse_equation, solve_hidden

# ------------------------------------------------------------------ parsing
def test_parse_basic_and_implicit_mult():
    eq = parse_equation("5x - 7 = 2x + 8")
    assert isinstance(eq, sp.Equality)
    x = sp.Symbol("x")
    assert sp.solve(eq.lhs - eq.rhs, x) == [5]


def test_parse_caret_power():
    eq = parse_equation("x^2 - 5x + 6 = 0")
    assert sp.expand(eq.lhs).coeff(sp.Symbol("x"), 2) == 1


def test_parse_unicode():
    assert parse_equation("x² − 5x + 6 = 0") is not None
    assert parse_equation("3×x = 6") is not None
    assert parse_equation("6÷2 = x") is not None


@pytest.mark.parametrize("bad", ["", None, "hello", "5x +", "x = = 3", "5x - 7", "1 = 2 = 3",
                                 "__import__('os').system('ls') = 3", "x.__class__ = 1", "9^9999 = x"])
def test_parse_bad_input_returns_none(bad):
    assert parse_equation(bad) is None


# ------------------------------------------------------------------ check_step
def _case(prev, cur, equivalent, err, final=None):
    r = check_step(prev, cur)
    assert r["equivalent"] is equivalent, (prev, cur, r)
    assert r["error_type"] == err, (prev, cur, r)
    if final is not None:
        assert r["final_answer_reached"] is final, (prev, cur, r)


LIN = "5*x - 7 = 2*x + 8"


@pytest.mark.parametrize("cur,eqv,err,final", [
    ("5x - 2x = 8 + 7", True, None, False),      # legit rearrangement
    ("3x = 15", True, None, False),
    ("x = 5", True, None, True),
    ("2x + 8 = 5x - 7", True, None, False),      # sides swapped
    ("x - 5 = 0", True, None, False),
    ("5x − 2x = 8 + 7", True, None, False),      # unicode minus
    ("5x - 2x = 8 - 7", False, "sign_error", False),   # moved 7 with wrong sign
    ("x = -5", False, "sign_error", True),
    ("3x = 16", False, "arithmetic_error", False),     # wrong arithmetic
    ("x = 4", False, "arithmetic_error", True),
    ("y = 5", False, "unrelated", True),
    ("5x - = 3", False, "not_parsable", False),
])
def test_linear_steps(cur, eqv, err, final):
    _case(LIN, cur, eqv, err, final)


def test_linear_with_brackets():
    _case("2(x + 3) = 10", "x + 3 = 5", True, None)
    _case("2(x + 3) = 10", "2x + 6 = 10", True, None)
    _case("2(x + 3) = 10", "2x + 3 = 10", False, "arithmetic_error")


QUAD = "x^2 - 5x + 6 = 0"


@pytest.mark.parametrize("cur,eqv,err,final", [
    ("(x - 2)*(x - 3) = 0", True, None, False),
    ("x^2 - 5x = -6", True, None, False),
    ("x^2 = 5x - 6", True, None, False),
    ("x² − 5x + 6 = 0", True, None, False),
    ("x = 2 or x = 3", True, None, True),          # two roots
    ("x = 2, 3", True, None, True),
    ("x = 2", False, "dropped_term", True),        # lost a root
    ("x = -2 or x = -3", False, "sign_error", True),
    ("x^2 + 5x + 6 = 0", False, "sign_error", False),
    ("x^2 - 5x - 6 = 0", False, "sign_error", False),
    ("x^2 - 5x = 0", False, "dropped_term", False),
    ("x^2 - 5x + 5 = 0", False, "arithmetic_error", False),
    ("x^2 - 5x + 6 =", False, "not_parsable", False),
])
def test_quadratic_steps(cur, eqv, err, final):
    _case(QUAD, cur, eqv, err, final)


def test_quadratic_no_real_roots():
    _case("x^2 + 1 = 0", "x^2 = -1", True, None)


AP_N = "3 + (n - 1)*4 = 55"
AP_T = "a_10 = 3 + 9*4"


@pytest.mark.parametrize("prev,cur,eqv,err", [
    (AP_N, "(n - 1)*4 = 52", True, None),
    (AP_N, "n - 1 = 13", True, None),
    (AP_N, "4n = 56", True, None),
    (AP_N, "n = 14", True, None),
    (AP_N, "n = -14", False, "sign_error"),
    (AP_N, "n = 13", False, "arithmetic_error"),
    (AP_N, "n = 15", False, "arithmetic_error"),
    (AP_T, "a_10 = 3 + 36", True, None),
    (AP_T, "a_10 = 39", True, None),
    (AP_T, "a_10 = 3 + 9*4", True, None),
    (AP_T, "a_10 = -39", False, "sign_error"),
    (AP_T, "a_10 = 12", False, "arithmetic_error"),
    (AP_T, "a_10 = 3 + 10*4", False, "arithmetic_error"),
    ("S = 10/2*(2*3 + 9*4)", "S = 5*42", True, None),
    ("S = 10/2*(2*3 + 9*4)", "S = 210", True, None),
    ("S = 10/2*(2*3 + 9*4)", "S = 21", False, "arithmetic_error"),
])
def test_ap_steps(prev, cur, eqv, err):
    _case(prev, cur, eqv, err)


def test_check_step_bad_input():
    assert check_step("hello world", "x = 5")["error_type"] == "not_parsable"
    assert check_step(LIN, "")["error_type"] == "not_parsable"
    assert check_step(None, None)["equivalent"] is False


# ------------------------------------------------------------------ solve_hidden
def test_solve_linear():
    assert solve_hidden("Solve for x: 5x - 7 = 2x + 8")["final_answer"] == "x = 5"


def test_solve_quadratic_two_roots():
    assert solve_hidden("Solve: x^2 - 5x + 6 = 0")["final_answer"] == "x = 2 or x = 3"


def test_solve_ap_nth_term():
    assert solve_hidden("Find the 10th term of the AP 3, 7, 11, ...")["final_answer"] == "a_10 = 39"


def test_solve_ap_sum_and_which_term():
    assert solve_hidden("Find the sum of the first 10 terms of the AP 3, 7, 11, ...")["final_answer"] == "S_10 = 210"
    assert solve_hidden("Which term of the AP 3, 7, 11, ... is 55?")["final_answer"] == "n = 14"


def test_solve_returns_steps_and_caches():
    text = "Solve: x^2 - 5x + 6 = 0"
    r1 = solve_hidden(text, problem_id="cache-1")
    assert r1["steps"]
    r1["final_answer"] = "tampered"          # mutating the result must not poison the cache
    assert solve_hidden(text, problem_id="cache-1")["final_answer"] == "x = 2 or x = 3"


def test_same_id_different_text_never_shares_answer():
    a = solve_hidden("Solve for x: 5x - 7 = 2x + 8", problem_id="p1")["final_answer"]
    b = solve_hidden("Solve for x: 3x = 12", problem_id="p1")["final_answer"]
    assert a == "x = 5" and b == "x = 4"


def _fake_llm(monkeypatch, reply):
    mod = types.ModuleType("llm")
    mod.callLLM = lambda prompt, *a, **k: reply
    monkeypatch.setitem(sys.modules, "llm", mod)


def test_word_problem_llm_trusts_sympy_when_they_disagree(monkeypatch):
    _fake_llm(monkeypatch, '{"equation": "2*x + 3 = 11", "final_answer": "x = 7", "steps": ["guess"]}')
    r = solve_hidden("Twice a number plus three is eleven. Find the number.", problem_id="wp-1")
    assert r["final_answer"] == "x = 4"


def test_unsolvable_returns_empty(monkeypatch):
    mod = types.ModuleType("llm")

    def boom(*a, **k):
        raise RuntimeError("no llm")
    mod.callLLM = boom
    monkeypatch.setitem(sys.modules, "llm", mod)
    assert solve_hidden("Why is the sky blue?", problem_id="none-1") == {"final_answer": "", "steps": []}
