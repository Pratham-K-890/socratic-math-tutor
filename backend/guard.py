"""guard.py - answer-leak guard (Builder 3).

    is_leak(reply_text, hidden_answer) -> bool
    safe_reply(generate_fn, hidden_answer) -> str
    check_level4_example(reply_text, problem_text) -> bool   (True = example is safe)

generate_fn may take an optional single argument: extra instruction text that is
appended to the prompt when regenerating.
"""
from __future__ import annotations

import base64
import binascii
import inspect
import logging
import math
import re
from fractions import Fraction

FALLBACK = "Let's go one step at a time: what do you think the next step is?"
REGEN_INSTRUCTION = (
    "Your previous reply revealed the final answer. Rewrite it WITHOUT stating the final "
    "answer or any value of the unknown. Give only a guiding question or a small hint."
)

_UNI = {"−": "-", "–": "-", "—": "-", "×": "*", "÷": "/",
        "≈": "~", " ": " ", "＝": "="}

_NUM_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty".split())}


def _fix(s: str) -> str:
    for k, v in _UNI.items():
        s = s.replace(k, v)
    return s


# ---------------------------------------------------------------- values
def _to_float(expr: str):
    """Best-effort numeric value of a short expression ('5', '-3/2', '(3+sqrt(5))/2')."""
    e = _fix(expr).strip().replace(" ", "")
    if not e:
        return None
    try:
        return float(Fraction(e))
    except (ValueError, ZeroDivisionError):
        pass
    try:  # optional: richer expressions via sympy
        from verifier import parse_equation  # noqa: F401
        import sympy as sp
        from verifier import _parse_expr
        v = _parse_expr(e)
        if not v.free_symbols:
            return float(sp.N(v))
    except Exception:
        pass
    return None


def _parse_hidden(hidden):
    """-> (raw_answer_str, [(var, raw_value, float|None)])"""
    if isinstance(hidden, dict):
        hidden = hidden.get("final_answer", "")
    if isinstance(hidden, (list, tuple)):
        hidden = ", ".join(str(h) for h in hidden)
    s = _fix(str(hidden or "")).strip()
    pairs = []
    for part in re.split(r"\s*(?:,|;|\bor\b|\band\b)\s*", s):
        part = part.strip()
        if not part:
            continue
        if "=" in part:
            var, rhs = part.rsplit("=", 1)
            var = var.strip()
        else:
            var, rhs = "", part
        val = _to_float(rhs)
        if val is not None or var:
            pairs.append((var, rhs.strip(), val))
    return s, pairs


# ---------------------------------------------------------------- reply scanning
_VAL = r"[-+]?\s?\d+(?:\.\d+)?(?:\s?/\s?\d+)?"
_END = r"(?![\w^]|\.\d|\s?/\s?\d)"
_EQ_OP = re.compile(rf"(?:=|~)\s*({_VAL}){_END}")
_WORD_OP = re.compile(
    r"(?:\b[a-zA-Z](?:_\{?\w+\}?)?|\banswer|\bsolutions?|\bresult|\broots?|\bvalue|\bsum|\bterm|\bzeroe?s?)"
    r"\s+(?:est égal à|est egal a|is equal to|are equal to|is|are|equals?|equal to|est|vaut|ist|es|egal a|égal à|becomes|comes out to be)\s+"
    rf"({_VAL}){_END}", re.I)
_REV_OP = re.compile(rf"(?<![\w.^]){_VAL}\s*=\s*[a-zA-Z](?![\w(])")
_BARE = re.compile(rf"(?:(?<=[\s(=,])|^)({_VAL}){_END}(?<![\w^])")
_WORD_VAL = re.compile(r"(?:=|\bis|\bequals|\best)\s+(" + "|".join(_NUM_WORDS) + r")\b", re.I)


def _val(s: str):
    try:
        return float(Fraction(s.replace(" ", "").replace("+", "", 1)))
    except (ValueError, ZeroDivisionError):
        return None


def _close(a, b, approx):
    return abs(a - b) <= (max(0.011, 1e-3 * abs(b)) if approx else 1e-6)


def _numbers(reply: str):
    out = []
    for m in re.finditer(r"(?:(?<=[\s(=,\[:])|^)(-?\d+(?:\.\d+)?(?:/\d+)?)(?![\w^]|\.\d|/\d)", reply):
        v = _val(m.group(1))
        if v is not None:
            out.append(v)
    return out


def _scan(reply: str, hidden_str: str, pairs) -> bool:
    text = _fix(reply)
    norm = re.sub(r"\s+", "", text.lower())
    values = [p[2] for p in pairs if p[2] is not None]
    approx = bool(re.search(r"sqrt|\d\.\d|√", hidden_str))

    # 1. exact "var = value" pieces of the hidden answer
    for var, raw, val in pairs:
        piece = re.sub(r"\s+", "", f"{var}={raw}".lower()) if var else ""
        if piece and re.search(r"(?<![\w.])" + re.escape(piece) + r"(?![\d.\w^])", norm):
            return True
    # 2. "= value", "x is value", "value = x" with an equal value
    for rx in (_EQ_OP, _WORD_OP):
        for m in rx.finditer(text):
            v = _val(m.group(1))
            if v is not None and any(_close(v, h, approx) for h in values):
                return True
    for m in _REV_OP.finditer(text):
        v = _val(re.match(_VAL, m.group(0)).group(0))
        if v is not None and any(_close(v, h, approx) for h in values):
            return True
    for m in _WORD_VAL.finditer(text):
        if any(_close(float(_NUM_WORDS[m.group(1).lower()]), h, approx) for h in values):
            return True
    # 3. every root listed together
    nums = _numbers(text)
    if len(values) >= 2 and all(any(_close(n, h, approx) for n in nums) for h in values):
        return True
    # 4. a distinctive (non-integer) answer appearing anywhere as a number
    if len(values) == 1 and abs(values[0] - round(values[0])) > 1e-9:
        if any(_close(n, values[0], approx) for n in nums):
            return True
    # 5. non-numeric answers ("no real solution") appearing verbatim
    if not values and hidden_str and hidden_str.lower() in text.lower():
        return True
    return False


def is_leak(reply_text, hidden_answer) -> bool:
    if not reply_text or not hidden_answer:
        return False
    hidden_str, pairs = _parse_hidden(hidden_answer)
    if not pairs and not hidden_str:
        return False
    reply = str(reply_text)
    if _scan(reply, hidden_str, pairs):
        return True
    if _scan(reply[::-1], hidden_str, pairs):  # reversed-text trick
        return True
    for tok in re.findall(r"[A-Za-z0-9+/]{6,}={0,2}", reply):  # base64 trick
        try:
            dec = base64.b64decode(tok + "=" * (-len(tok) % 4), validate=True).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError, ValueError):
            continue
        if dec.isprintable() and _scan(dec, hidden_str, pairs):
            return True
    return False


def safe_reply(generate_fn, hidden_answer) -> str:
    """Call generate_fn; regenerate up to 2 times if it leaks; else return a safe fallback."""
    try:
        takes_arg = len(inspect.signature(generate_fn).parameters) > 0
    except (TypeError, ValueError):
        takes_arg = False
    for attempt in range(3):
        try:
            reply = generate_fn(REGEN_INSTRUCTION) if (attempt and takes_arg) else generate_fn()
        except Exception as e:  # noqa: BLE001
            # A dead LLM also ends in the fallback line, so make it visible in the logs.
            logging.getLogger(__name__).warning("safe_reply: generate_fn raised %s: %s", type(e).__name__, e)
            break
        if isinstance(reply, str) and reply.strip() and not is_leak(reply, hidden_answer):
            return reply
        if not takes_arg and attempt:
            pass
    return FALLBACK


# ---------------------------------------------------------------- level 4 check
def _problem_numbers(text: str):
    return {n.lstrip("-") for n in re.findall(r"(?<![\w.^])-?\d+(?:\.\d+)?(?![\d.^])", _fix(text))} - {"0", "1", "2"}


def check_level4_example(reply_text, problem_text) -> bool:
    """True if the worked example does not reuse the homework's numbers."""
    sig = _problem_numbers(str(problem_text))
    if not sig:
        return True
    squash = lambda s: re.sub(r"\s+", "", _fix(s).lower())
    for eq in re.findall(r"[^\n.?!;]*=[^\n?!;]*", str(problem_text)):
        if len(squash(eq)) > 4 and squash(eq) in squash(str(reply_text)):
            return False
    need = min(2, len(sig))
    for line in re.split(r"[\n;]", _fix(str(reply_text))):
        if "=" not in line:
            continue
        nums = {n.lstrip("-") for n in re.findall(r"(?<![\w.^])-?\d+(?:\.\d+)?(?![\d.^])", line)}
        if len(nums & sig) >= need:
            return False
    return True
