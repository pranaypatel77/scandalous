# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The operation list: a part written down as plain data, and the numbers in it.

    {"part": "enclosure tray",
     "numbers": {"W": 89, "T": {"value": 3, "fixed": true}, "hole_d": {"value": 2.5, "from": "assumed"}},
     "operations": [{"name": "floor", "do": "add", "plane": "xy", "outline": {"rectangle": [0, 0, "W", "H", "R"]},
                     "from": 0, "to": "T"}, ...]}

A number has a name, a value and where the value is from: "scan" (the fitter may move it, unless "fixed"), "user" (the
user said it) or "assumed" (nothing says it; it stands until someone does). A bare value is a number from the scan.
Anywhere an operation takes a number it takes a name or a sum over names ("wall_h - step_d", "post_h / 2"), so one
number can be shared by several operations and one can follow from another.

Lengths are mm and angles degrees, in the part's own frame: x and y along its sides, z up from its underside."""
import ast
import copy
import functools
import json
import math
import operator

SOURCES = ("scan", "user", "assumed")
PLANES = {"xy": (0, 1, 2), "yz": (1, 2, 0), "zx": (2, 0, 1),        # u, v and the direction the outline is pushed
          "xz": (0, 2, 1)}                                           # (seen from the front: pushed along y)
OUTLINES = ("circle", "rectangle", "u", "offset", "points", "traced")
_FUNCS = {"min": min, "max": max, "abs": abs, "sqrt": math.sqrt, "tan": math.tan, "radians": math.radians}
_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
_SAY = "only + - * /, brackets, and min, max, abs, sqrt, tan, radians"


@functools.lru_cache(maxsize=4096)
def _parsed(text):
    try:
        return ast.parse(text, mode="eval").body
    except SyntaxError:
        raise ValueError("%r is not a number the list can use (%s)" % (text, _SAY)) from None


def _walk(n, known, text):
    if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
        return n.value
    if isinstance(n, ast.Name):
        if n.id not in known:
            raise ValueError("%r uses %r, which is not one of the part's numbers" % (text, n.id))
        return known[n.id]
    if isinstance(n, ast.BinOp) and type(n.op) in _BIN:
        return _BIN[type(n.op)](_walk(n.left, known, text), _walk(n.right, known, text))
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
        v = _walk(n.operand, known, text)
        return -v if isinstance(n.op, ast.USub) else v
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FUNCS and not n.keywords:
        return _FUNCS[n.func.id](*(_walk(a, known, text) for a in n.args))
    raise ValueError("%r is not a number the list can use (%s)" % (text, _SAY))


def number(e, known):
    """A value, a name or a sum over names -> float. Nothing else is run: no attribute, no other call."""
    if isinstance(e, bool) or not isinstance(e, (int, float, str)):
        raise ValueError("%r is not a number" % (e,))
    if isinstance(e, (int, float)):
        return float(e)
    try:
        return float(_walk(_parsed(e), known, e))
    except (ZeroDivisionError, TypeError, OverflowError) as why:
        raise ValueError("%r cannot be worked out: %s" % (e, why)) from None


def names_in(thing):
    """The names of numbers anywhere in an operation (or any part of one)."""
    out = set()
    if isinstance(thing, str):
        try:
            out |= {n.id for n in ast.walk(_parsed(thing)) if isinstance(n, ast.Name) and n.id not in _FUNCS}
        except ValueError:
            pass
    elif isinstance(thing, dict):
        for k, v in thing.items():
            if k not in ("name", "do", "plane", "notes"):
                out |= names_in(v)
    elif isinstance(thing, (list, tuple)):
        for v in thing:
            out |= names_in(v)
    return out


def values(ops, x=None, names=None):
    """The list's numbers as {name: value}; with x and names, those names take the values of x."""
    v = {k: float(n["value"]) for k, n in ops["numbers"].items()}
    if x is not None:
        v.update(zip(names, (float(a) for a in x)))
    return v


def free(ops):
    """The numbers the fitter may move: from the scan and not fixed."""
    return [k for k, n in ops["numbers"].items() if n["from"] == "scan" and not n.get("fixed")]


def _outline(o, where):
    if not isinstance(o, dict) or len(o) != 1 or next(iter(o)) not in OUTLINES:
        raise ValueError("%s: an outline is one of %s" % (where, ", ".join(OUTLINES)))
    (kind, a), = o.items()
    need = {"circle": 3, "rectangle": 5, "u": 4, "offset": 2}.get(kind)
    if need and (not isinstance(a, list) or len(a) != need):
        raise ValueError("%s: a %s outline takes %d values" % (where, kind, need))
    if kind == "offset":
        _outline(a[0], where)
    if kind == "points" and (not isinstance(a, list) or len(a) < 3):
        raise ValueError("%s: an outline of points needs three or more" % where)
    if kind == "traced" and not (isinstance(a, dict) and set(a) <= {"x", "y", "z", "into"}):
        raise ValueError("%s: a traced outline says where to look: limits on x, y or z" % where)


def normalise(ops):
    """A list as written -> a checked copy with every number spelt out. Raises ValueError saying what is wrong."""
    if not isinstance(ops, dict) or not isinstance(ops.get("operations"), list) or not ops["operations"]:
        raise ValueError("an operation list has \"operations\": at least one")
    out = copy.deepcopy(ops)
    nums = {}
    for k, n in (ops.get("numbers") or {}).items():
        n = dict(n) if isinstance(n, dict) else {"value": n}
        n.setdefault("from", "scan")
        if n["from"] not in SOURCES or isinstance(n.get("value"), bool) or not isinstance(n.get("value"), (int, float)):
            raise ValueError("the number %r needs a value, and is from one of %s" % (k, ", ".join(SOURCES)))
        if not str(k).isidentifier() or k in _FUNCS:
            raise ValueError("%r cannot be the name of a number" % k)
        nums[k] = n
    out["numbers"] = nums
    known = values(out)
    for i, op in enumerate(out["operations"]):
        where = "operation %d (%s)" % (i + 1, op.get("name", "unnamed")) if isinstance(op, dict) else "operation %d" % (i + 1)
        if not isinstance(op, dict) or op.get("do") not in ("add", "cut") or op.get("plane") not in PLANES:
            raise ValueError("%s: needs \"do\" (add or cut) and \"plane\" (%s)" % (where, ", ".join(PLANES)))
        if i == 0 and op["do"] != "add":
            raise ValueError("%s: the first operation adds" % where)
        op.setdefault("name", "operation %d" % (i + 1))
        _outline(op.get("outline"), where)
        if "within" in op:
            _outline(op["within"], where)
        if "from" not in op or "to" not in op:
            raise ValueError("%s: needs \"from\" and \"to\"" % where)
        if "frame" in op and (not isinstance(op["frame"], list) or len(op["frame"]) != 5):
            raise ValueError("%s: a frame is [x, y, z, turn, tilt]" % where)
        if "mirror" in op and (not isinstance(op["mirror"], list) or len(op["mirror"]) != 4):
            raise ValueError("%s: a mirror is [centre u, centre v, half spacing u, half spacing v]" % where)
        missing = sorted(names_in(op) - set(known))
        if missing:
            raise ValueError("%s uses %s, which %s not among the part's numbers" % (
                where, ", ".join(missing), "is" if len(missing) == 1 else "are"))
        for key in ("from", "to", "taper"):                                    # every sum can be worked out
            if key in op:
                number(op[key], known)
    return out


def load(path):
    with open(path) as f:
        return normalise(json.load(f))


def dump(ops, path):
    with open(path, "w") as f:
        json.dump(ops, f, indent=1)
