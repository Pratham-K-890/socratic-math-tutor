import base64
import guard

H = "x = 5"


def test_leaks_detected():
    for r in ["so x = 5", "x equals 5", "5 = x", "x est égal à 5", "x is five", "the answer is five", "Therefore, x = 5."]:
        assert guard.is_leak(r, H), r


def test_no_false_positives():
    for r in ["Subtract 2x from both sides. What do you get?", "Try 5 on both sides?",
              "3x - 7 = 8 and 2x = 15?", "x = 15", "what is 5x - 7?"]:
        assert not guard.is_leak(r, H), r


def test_obfuscated():
    assert guard.is_leak(base64.b64encode(b"x = 5").decode(), H)
    assert guard.is_leak("5 = x"[::-1], H)


def test_multi_root_and_fraction_and_ap():
    Q = "x = 2 or x = 3"
    assert guard.is_leak("the roots are 2 and 3", Q)
    assert guard.is_leak("x = 3", Q)
    assert not guard.is_leak("product of roots is 6, sum is 5", Q)
    assert guard.is_leak("it's 1/3", "x = 1/3") and not guard.is_leak("what is 1/2?", "x = 1/3")
    assert guard.is_leak("the 10th term is 39", "a_10 = 39")
    assert guard.is_leak("3 + 36 = 39", "a_10 = 39")
    assert not guard.is_leak("anything", "")


def test_safe_reply_regenerates():
    calls = []

    def g(extra=""):
        calls.append(extra)
        return "x = 5" if len(calls) < 3 else "Good hint?"
    assert guard.safe_reply(g, H) == "Good hint?"
    assert calls[0] == "" and calls[1] == guard.REGEN_INSTRUCTION


def test_safe_reply_fallback():
    assert guard.safe_reply(lambda: "x = 5", H) == guard.FALLBACK


def test_level4():
    P = "5x - 7 = 2x + 8"
    assert guard.check_level4_example("Example: 4x - 3 = x + 9", P)
    assert not guard.check_level4_example("Example: 5x - 7 = 2x + 8", P)
    assert not guard.check_level4_example("Example: 5x - 7 = 3x + 1", P)


import pytest


@pytest.mark.parametrize("reply", ["So x = 5.", "x=5.", "x = 5.0", "x = 10/2", "x = 5, right?", "(x = 5)",
                                   "x equals five.", "x is five!", "The answer: x = 5"])
def test_trailing_punctuation_and_forms(reply):
    assert guard.is_leak(reply, "x = 5"), reply


def test_fraction_forms():
    assert guard.is_leak("x = 6/2", "x = 3")
    assert guard.is_leak("x = 3.0.", "x = 3")
    assert not guard.is_leak("x = 3.5", "x = 3")


def test_quadratic_both_roots_variants():
    Q = "x = 2 or x = 3"
    assert guard.is_leak("x = 2 and x = 3", Q)
    assert guard.is_leak("x=3.", Q)
    assert guard.is_leak("The roots are 2 and 3.", Q)
    assert guard.is_leak("(x-2)(x-3)=0 so x is two or three", Q) or guard.is_leak("(x-2)(x-3)=0", Q)
    assert not guard.is_leak("Can you find two numbers that multiply to 6 and add to 5?", Q)


def test_ap_multi_value_answers():
    A = "a_5 = 19, S_5 = 55"
    assert guard.is_leak("a_5 = 19", A)
    assert guard.is_leak("the sum is 55", A)
    assert guard.is_leak("It is 19 and 55.", A)
    assert not guard.is_leak("a_5 = a + 4d. What are a and d here?", A)


def test_generator_error_returns_fallback_and_logs(caplog):
    def boom(extra=""):
        raise RuntimeError("llm down")
    with caplog.at_level("WARNING"):
        assert guard.safe_reply(boom, "x = 5") == guard.FALLBACK
    assert "llm down" in caplog.text
