"""verifier.py - sympy based checks for the Socratic Class 10 maths tutor (Builder 3).

Public interface (shared with Builder 2):
    parse_equation(text)              -> sympy Eq or None
    check_step(previous, current)     -> {equivalent, final_answer_reached, error_type}
    solve_hidden(problem_text, problem_id=None) -> {final_answer, steps}
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import string
from typing import Optional

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)
_LOCAL = {c: sp.Symbol(c) for c in string.ascii_letters}
_LOCAL["sqrt"] = sp.sqrt

ALL = "ALL"  # solution-set marker for identities (0 = 0)

# --------------------------------------------------------------------------
# Normalisation / parsing
# --------------------------------------------------------------------------
_UNI = {
    "\u2212": "-", "\u2013": "-", "\u2014": "-", "\u2010": "-",
    "\u00d7": "*", "\u00b7": "*", "\u22c5": "*", "\u2022": "*",
    "\u00f7": "/", "\uff1d": "=", "\u00a0": " ",
    "\u00b2": "^2", "\u00b3": "^3", "\u2074": "^4",
    "\u221a": "sqrt", "\u2264": "<=", "\u2265": ">=",
    "\u2044": "/", "\u2215": "/",
}
_SUPER = {"\u00bd": "1/2", "\u00bc": "1/4", "\u00be": "3/4"}


def _unicode_fix(text) -> str:
    t = str(text)
    for k, v in {**_UNI, **_SUPER}.items():
        t = t.replace(k, v)
    t = t.replace("\\cdot", "*").replace("\\times", "*").replace("\\left", "").replace("\\right", "")
    t = re.sub(r"\^\{([^}]*)\}", r"^(\1)", t)
    t = re.sub(r"\\frac\{([^}]*)\}\{([^}]*)\}", r"((\1)/(\2))", t)
    t = t.replace("==", "=")
    t = t.replace("$", "")
    # "sqrt 5" / "sqrt5" -> "sqrt(5)"
    t = re.sub(r"sqrt\s*(\d+(?:\.\d+)?)", r"sqrt(\1)", t)
    return t


_ALLOWED = re.compile(r"^[0-9A-Za-z_+\-*/^().=,\s]*$")


def normalise(text) -> Optional[str]:
    """Return a sympy-friendly string, or None if the text is unsafe/invalid."""
    if text is None:
        return None
    t = _unicode_fix(text).strip()
    t = t.rstrip(".;")
    if not t or len(t) > 200:
        return None
    if not _ALLOWED.match(t):
        return None
    if "__" in t or re.search(r"[A-Za-z_]\s*\.", t):
        return None  # no attribute access
    if re.search(r"\^\s*\(?\s*\d{3,}", t) or "**" in t:
        return None  # no giant exponents
    return t


def _parse_expr(s: str):
    e = parse_expr(s, local_dict=dict(_LOCAL), transformations=TRANSFORMS, evaluate=True)
    if not isinstance(e, sp.Expr):
        raise ValueError("not an expression")
    return e


def parse_equation(text):
    """Parse 'lhs = rhs' into sp.Eq (unevaluated). Return None on any failure."""
    try:
        t = normalise(text)
        if t is None or t.count("=") != 1 or "," in t:
            return None
        left, right = t.split("=")
        if not left.strip() or not right.strip():
            return None
        return sp.Eq(_parse_expr(left), _parse_expr(right), evaluate=False)
    except Exception:
        return None


# --------------------------------------------------------------------------
# Solution sets
# --------------------------------------------------------------------------
def _num_close(a, b, tol=1e-9) -> bool:
    try:
        return abs(complex(sp.N(a - b))) < tol
    except Exception:
        return False


def _same_sets(a, b) -> bool:
    if a is None or b is None:
        return False
    if a == ALL or b == ALL:
        return a == b
    if len(a) != len(b):
        return False
    return all(any(_num_close(x, y) for y in b) for x in a) and \
        all(any(_num_close(x, y) for x in a) for y in b)


def _expr_of(eq):
    return sp.expand(eq.lhs - eq.rhs)


def _solution_set(eq, var):
    """Real solutions of eq in var as a frozenset, ALL for identities, None on failure."""
    try:
        expr = _expr_of(eq)
        if not expr.free_symbols:
            return ALL if sp.simplify(expr) == 0 else frozenset()
        if var is None or var not in expr.free_symbols:
            # variable cancelled but others remain: not solvable for var
            return None if var is not None else None
        sols = sp.solve(expr, var)
        out = []
        for s in sols:
            s = sp.simplify(s)
            if s.free_symbols:
                return None
            if s.is_real is False:
                continue
            if not any(_num_close(s, o) for o in out):
                out.append(s)
        return frozenset(out)
    except Exception:
        return None


def _statement_values(text):
    """Parse 'x = 2', 'x = 2 or x = 3', 'x = 2, 3', 'x = +-3'. -> (symbol, [values]) or None."""
    try:
        raw = str(text)
        if "\u00b1" in raw:
            a = _statement_values(raw.replace("\u00b1", "+", 1))
            b = _statement_values(raw.replace("\u00b1", "-", 1))
            if a and b and a[0] == b[0]:
                return a[0], a[1] + [v for v in b[1] if not any(_num_close(v, w) for w in a[1])]
            return None
        t = _unicode_fix(raw).strip().rstrip(".;")
        parts = [p for p in re.split(r"\s*(?:,|;|\bor\b|\band\b|&)\s*", t) if p.strip()]
        if not parts:
            return None
        var, vals = None, []
        for p in parts:
            if "=" in p:
                eq = parse_equation(p)
                if eq is None:
                    return None
                l, r = eq.lhs, eq.rhs
                if isinstance(l, sp.Symbol) and not r.free_symbols:
                    s, v = l, r
                elif isinstance(r, sp.Symbol) and not l.free_symbols:
                    s, v = r, l
                else:
                    return None
                if var is not None and s != var:
                    return None
                var = s
            else:
                n = normalise(p)
                if n is None or var is None:
                    return None
                v = _parse_expr(n)
                if v.free_symbols:
                    return None
            vals.append(v)
        return (var, vals) if var is not None else None
    except Exception:
        return None


def _degree(eq, var):
    try:
        return sp.Poly(_expr_of(eq), var).degree()
    except Exception:
        return None


def _raw_terms(eq):
    """Signed terms of lhs - rhs, kept un-combined (so a flipped 7 is visible)."""
    return list(sp.Add.make_args(eq.lhs)) + [-t for t in sp.Add.make_args(eq.rhs)]


# --------------------------------------------------------------------------
# check_step
# --------------------------------------------------------------------------
def _result(eq_, final, err):
    return {"equivalent": bool(eq_), "final_answer_reached": bool(final), "error_type": err}


def check_step(previous, current):
    prev_eq = parse_equation(previous)
    stmt = _statement_values(current)
    cur_eq = parse_equation(current)
    if prev_eq is None or (cur_eq is None and stmt is None):
        return _result(False, False, "not_parsable")

    final = stmt is not None  # looks like "x = number(s)"

    # decide the variable
    syms = set(prev_eq.free_symbols)
    syms |= {stmt[0]} if stmt is not None else set(cur_eq.free_symbols)
    if len(syms) > 1:
        return _result(False, final, "unrelated")
    var = next(iter(syms)) if syms else None

    prev_set = _solution_set(prev_eq, var)
    if stmt is not None:
        uniq = []
        for v in stmt[1]:
            if not any(_num_close(v, u) for u in uniq):
                uniq.append(v)
        cur_set = frozenset(uniq)
    else:
        cur_set = _solution_set(cur_eq, var)
    if prev_set is None or cur_set is None:
        return _result(False, final, "not_parsable")

    if _same_sets(prev_set, cur_set):
        return _result(True, final, None)
    return _result(False, final, _classify(prev_eq, cur_eq, prev_set, cur_set, var))


def _classify(prev_eq, cur_eq, prev_set, cur_set, var):
    if prev_set == ALL or cur_set == ALL or not prev_set or not cur_set:
        return "arithmetic_error"
    # a) all solutions have the opposite sign
    if len(prev_set) == len(cur_set) and _same_sets(frozenset(-v for v in prev_set), cur_set):
        return "sign_error"
    # b) student kept only some of the roots
    if len(cur_set) < len(prev_set) and all(any(_num_close(c, p) for p in prev_set) for c in cur_set):
        return "dropped_term"
    # c) one term of the previous equation changed sign / disappeared
    terms = _raw_terms(prev_eq)
    for i, t in enumerate(terms):
        flipped = sp.Add(*terms) - 2 * t
        if _same_sets(_solution_set(sp.Eq(flipped, 0, evaluate=False), var), cur_set):
            return "sign_error"
    for i, t in enumerate(terms):
        dropped = sp.Add(*terms) - t
        if _same_sets(_solution_set(sp.Eq(dropped, 0, evaluate=False), var), cur_set):
            return "dropped_term"
    # d) same shape, wrong numbers
    if cur_eq is not None:
        dp, dc = _degree(prev_eq, var), _degree(cur_eq, var)
        if dp is not None and dp == dc:
            return "arithmetic_error"
        return "unrelated"
    return "arithmetic_error" if len(cur_set) == len(prev_set) else "unrelated"


# --------------------------------------------------------------------------
# Hidden solver
# --------------------------------------------------------------------------
def _fmt(v) -> str:
    v = sp.nsimplify(v) if isinstance(v, sp.Float) else sp.simplify(v)
    if v.is_Integer:
        return str(int(v))
    if v.is_Rational:
        return f"{v.p}/{v.q}"
    return str(v).replace("**", "^")


def _fmt_set(var, vals) -> str:
    vals = sorted(vals, key=lambda z: float(sp.re(sp.N(z))))
    return " or ".join(f"{var} = {_fmt(v)}" for v in vals)


_WORD = re.compile(r"^[A-Za-z]{2,}[:,.?!]*$")


def _extract_equations(text):
    t = _unicode_fix(text)
    t = re.sub(r"\bfor\s+[a-zA-Z]\b", " ", t, flags=re.I)
    pieces = re.split(r"[\n;]|\band\b(?=[^=]*=)", t)
    out = []
    for p in pieces:
        if "=" not in p:
            continue
        if ":" in p.split("=")[0]:
            p = p.split(":", 1)[1]
        toks = p.split()
        while toks and _WORD.match(toks[0]):
            toks.pop(0)
        while toks and _WORD.match(toks[-1]):
            toks.pop()
        s = " ".join(toks).strip().rstrip(".,?!")
        eq = parse_equation(s)
        if eq is not None:
            out.append(eq)
    if not out and re.search(r"\b(roots?|zeroes|zeros)\b", t, re.I):
        body = re.split(r"\bof\b|:", t, maxsplit=1, flags=re.I)[-1].strip().rstrip(".?")
        eq = parse_equation(body + " = 0")
        if eq is not None:
            out.append(eq)
    return out


def _solve_equations(eqs):
    symbols = set().union(*(e.free_symbols for e in eqs))
    if len(eqs) == 1 and len(symbols) == 1:
        eq = eqs[0]
        var = next(iter(symbols))
        sols = _solution_set(eq, var)
        if sols is None:
            return None
        expr = _expr_of(eq)
        steps = [f"Start with {sp.sstr(eq.lhs)} = {sp.sstr(eq.rhs)}",
                 f"Move everything to one side: {sp.sstr(expr)} = 0"]
        deg = _degree(eq, var)
        if deg == 1:
            a, b = sp.Poly(expr, var).all_coeffs()
            steps.append(f"Linear form a*{var} + b = 0 with a = {_fmt(a)}, b = {_fmt(b)}")
            steps.append(f"{var} = -b/a")
        elif deg == 2:
            a, b, c = sp.Poly(expr, var).all_coeffs()
            steps.append(f"Quadratic a*{var}^2 + b*{var} + c = 0 with a = {_fmt(a)}, b = {_fmt(b)}, c = {_fmt(c)}")
            steps.append(f"Discriminant D = b^2 - 4ac = {_fmt(b**2 - 4*a*c)}")
        if sols == ALL:
            return {"final_answer": "infinitely many solutions", "steps": steps}
        if not sols:
            return {"final_answer": "no real solution", "steps": steps}
        ans = _fmt_set(var, sols)
        steps.append(ans)
        return {"final_answer": ans, "steps": steps}
    if len(eqs) >= 2 and len(symbols) == 2:
        try:
            syms = sorted(symbols, key=lambda s: s.name)
            sol = sp.solve([_expr_of(e) for e in eqs], syms, dict=True)
        except Exception:
            return None
        if len(sol) != 1 or len(sol[0]) != 2:
            return None
        ans = ", ".join(f"{s.name} = {_fmt(sol[0][s])}" for s in syms)
        return {"final_answer": ans, "steps": ["Eliminate one variable, then substitute back.", ans]}
    return None


_NUM = r"[-+]?\d+(?:\.\d+)?(?:/\d+)?"


def _r(s):
    return sp.Rational(s.replace("+", "", 1)) if s else None


def _solve_ap(text):
    t = _unicode_fix(text)
    low = t.lower()
    if not re.search(r"\bA\.?P\.?\b|arithmetic|common difference|first term|nth term|sequence|series", t, re.I):
        return None
    a = d = n = target = last = None
    m = re.search(rf"({_NUM})\s*,\s*({_NUM})\s*,\s*({_NUM})", t)
    if m:
        a = _r(m.group(1))
        d = _r(m.group(2)) - a
    m = re.search(rf"first term[^\d+\-]*({_NUM})", low) or re.search(rf"\ba(?:_?1)?\s*=\s*({_NUM})", low)
    if m:
        a = _r(m.group(1))
    m = re.search(rf"common difference[^\d+\-]*({_NUM})", low) or re.search(rf"\bd\s*=\s*({_NUM})", low)
    if m:
        d = _r(m.group(1))
    m = re.search(r"(\d+)\s*(?:st|nd|rd|th)\s+term", low) or re.search(r"first\s+(\d+)\s+terms", low) \
        or re.search(r"sum of\s+(\d+)\s+terms", low) or re.search(r"\bn\s*=\s*(\d+)", low)
    if m:
        n = int(m.group(1))
    m = re.search(rf"last term[^\d+\-]*({_NUM})", low) or re.search(rf"\bl\s*=\s*({_NUM})", low)
    if m:
        last = _r(m.group(1))
    m = re.search(rf"which term.*?\bis\s*({_NUM})", low)
    if m:
        target = _r(m.group(1))

    if a is not None and d is not None and n is not None and "sum" in low:
        s = sp.Rational(n, 2) * (2 * a + (n - 1) * d)
        return {"final_answer": f"S_{n} = {_fmt(s)}",
                "steps": [f"a = {_fmt(a)}, d = {_fmt(d)}, n = {n}",
                          "S_n = n/2 * (2a + (n-1)d)", f"S_{n} = {_fmt(s)}"]}
    if a is not None and last is not None and n is not None and "sum" in low:
        s = sp.Rational(n, 2) * (a + last)
        return {"final_answer": f"S_{n} = {_fmt(s)}",
                "steps": ["S_n = n/2 * (a + l)", f"S_{n} = {_fmt(s)}"]}
    if a is not None and d not in (None, 0) and target is not None and "which term" in low:
        k = (target - a) / d + 1
        if k.is_Integer and k > 0:
            return {"final_answer": f"n = {_fmt(k)}",
                    "steps": ["a_n = a + (n-1)d", f"{_fmt(target)} = {_fmt(a)} + (n-1)*{_fmt(d)}", f"n = {_fmt(k)}"]}
        return {"final_answer": "not a term of this AP", "steps": ["a_n = a + (n-1)d", "n is not a positive integer"]}
    if a is not None and d is not None and n is not None:
        v = a + (n - 1) * d
        return {"final_answer": f"a_{n} = {_fmt(v)}",
                "steps": [f"a = {_fmt(a)}, d = {_fmt(d)}", "a_n = a + (n-1)d", f"a_{n} = {_fmt(v)}"]}
    return None


_LLM_PROMPT = """You are a maths answer key. Solve this Class 10 word problem.
Reply with ONLY JSON: {{"equation": "<single-variable equation in plain text like 5*x - 7 = 2*x + 8, or empty>",
"final_answer": "<e.g. x = 5>", "steps": ["..."]}}

Problem: {problem}"""


def _call_llm(prompt):
    from llm import callLLM  # Builder 2's wrapper
    out = callLLM(prompt)
    if hasattr(out, "__await__"):
        import asyncio, concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(1) as ex:
            async def _w():
                return await out
            out = ex.submit(asyncio.run, _w()).result()
    return out


def _solve_with_llm(text):
    try:
        raw = _call_llm(_LLM_PROMPT.format(problem=text))
        data = raw if isinstance(raw, dict) else json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
    except Exception:
        return None
    final = str(data.get("final_answer", "")).strip()
    steps = [str(s) for s in data.get("steps", [])]
    eq = parse_equation(data.get("equation") or "")
    if eq is not None and len(eq.free_symbols) == 1:
        var = next(iter(eq.free_symbols))
        sols = _solution_set(eq, var)
        if sols not in (None, ALL) and sols:
            checked = _fmt_set(var, sols)
            if not final or not _same_final(final, checked):
                steps.append("(corrected by sympy)")
                final = checked  # trust sympy over the LLM
    return {"final_answer": final, "steps": steps} if final else None


def _same_final(a, b):
    sa = _statement_values(a)
    sb = _statement_values(b)
    return bool(sa and sb and _same_sets(frozenset(sa[1]), frozenset(sb[1])))


_CACHE: dict = {}


def solve_hidden(problem_text, problem_id=None):
    """Solve the homework problem privately. Never show this to the student."""
    # key on the id we are given AND the text, so a reused id like "p1" can never return another problem's answer
    key = f"{problem_id}:{hashlib.sha1(str(problem_text).encode()).hexdigest()}"
    if key in _CACHE:
        return copy.deepcopy(_CACHE[key])
    res = None
    try:
        res = _solve_ap(problem_text)
        if res is None:
            eqs = _extract_equations(problem_text)
            if eqs:
                res = _solve_equations(eqs)
    except Exception:
        res = None
    if res is None:
        res = _solve_with_llm(problem_text)
    if res is None:
        return {"final_answer": "", "steps": []}  # not cached: caller may retry
    _CACHE[key] = res
    return copy.deepcopy(res)
