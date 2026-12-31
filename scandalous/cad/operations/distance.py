# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""How far any point is from the part an operation list describes: one function for every list.

An operation pushes its outline from one height to another along its plane's normal, optionally narrowing as it goes
(taper), in its own frame if it has one, several times over if it is mirrored or placed. The part is the operations
in order: an "add" joins, a "cut" takes away. The distance is negative inside the part and zero on its surface, so a
scan's points should all be near zero: that is what the fitter asks for and what the check reads."""
import copy
import math

import numpy as np

from scandalous.cad.operations import outlines as O
from scandalous.cad.operations.oplist import PLANES, number


def frame(op, known):
    """An operation's own frame, "frame": [x, y, z, turn about z, tilt about its own x] -> (origin, R with the
    frame's axes as columns), or None when it works in the part's frame."""
    if "frame" not in op:
        return None
    x, y, z, turn, tilt = (number(e, known) for e in op["frame"])
    a, b = math.radians(turn), math.radians(tilt)
    Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    return np.array([x, y, z]), Rz @ Rx


def copies(op, known):
    """Where the outline is placed: once, at the four mirrored places, or at each place listed."""
    if "mirror" in op:
        cu, cv, du, dv = (number(e, known) for e in op["mirror"])
        return [(cu + i * du, cv + j * dv) for i in (-1, 1) for j in (-1, 1)]
    if "at" in op:
        return [(number(a, known), number(b, known)) for a, b in op["at"]]
    return [(0.0, 0.0)]


def of_operation(op, known, X):
    """Signed distance of points X (N, 3) from what one operation makes."""
    fr = frame(op, known)
    if fr is not None:
        X = (X - fr[0]) @ fr[1]
    iu, iv, i_n = PLANES[op["plane"]]
    lo, hi = number(op["from"], known), number(op["to"], known)
    k, extra = O.shape(op["outline"], known)
    lean = math.tan(math.radians(number(op.get("taper", 0.0), known)))
    n = X[:, i_n]
    ends = np.maximum(lo - n, n - hi)
    out = None
    for su, sv in copies(op, known):
        flat = O.distance(k, extra, X[:, iu] - su, X[:, iv] - sv) + lean * (n - lo)
        d = np.minimum(np.maximum(flat, ends), 0) + np.hypot(np.maximum(flat, 0), np.maximum(ends, 0))
        out = d if out is None else np.minimum(out, d)
    if "within" in op:                                              # cut to a second outline, seen from above
        k2, e2 = O.shape(op["within"], known)
        out = np.maximum(out, O.distance(k2, e2, X[:, 0], X[:, 1]))
    return out


def of_part(ops, known, X, upto=None):
    """Signed distance of points X (N, 3) from the part: the operations applied in order (the first `upto` of them)."""
    d = None
    for op in ops["operations"][:upto]:
        di = of_operation(op, known, X)
        d = di if d is None else (np.minimum(d, di) if op["do"] == "add" else np.maximum(d, -di))
    return d


def nearest(ops, known, X):
    """Which operation's surface each point is nearest: an index into the operations."""
    return np.stack([np.abs(of_operation(op, known, X)) for op in ops["operations"]]).argmin(0)


def traced(ops):
    """Whether any outline of the list is read from the scan."""
    return any("traced" in op["outline"] or "traced" in op.get("within", {}) for op in ops["operations"])


LEVELS = 25             # cuts through the mesh that a traced outline is taken from


def resolve(ops, known, Q, mesh=None):
    """A copy of the list with every traced outline read from the scan (part frame), each seen in its operation's
    frame as the numbers stand. A list with none comes back as it is. The scan's points Q say where to look (the
    outline's limits); with the scan's closed mesh (V, F) the outline is the mesh cut there, which has an inside
    even where a face was not scanned or runs into the rest of the part; without it, or where the mesh is open,
    the outline is the one the points themselves make."""
    if not traced(ops):
        return ops
    out = copy.deepcopy(ops)
    for op in out["operations"]:
        for key in ("outline", "within"):
            if "traced" not in op.get(key, {}):
                continue
            keep = np.ones(len(Q), bool)
            into = number(op[key]["traced"].get("into", 0.0), known) if key == "outline" else 0.0
            for axis, (lo, hi) in ((a, b) for a, b in op[key]["traced"].items() if a != "into"):
                c = Q[:, "xyz".index(axis)]
                keep &= (c > number(lo, known)) & (c < number(hi, known))
            fr = frame(op, known)
            L = Q[keep] if fr is None else (Q[keep] - fr[0]) @ fr[1]
            iu, iv, _ = PLANES[op["plane"]] if key == "outline" else PLANES["xy"]
            pts = None
            if mesh is not None and len(L) >= 50:
                V = np.asarray(mesh[0], float)
                V = V if fr is None else (V - fr[0]) @ fr[1]
                iw = 3 - iu - iv
                box = (L[:, [iu, iv]].min(0), L[:, [iu, iv]].max(0))
                levels = np.percentile(L[:, iw], np.linspace(0.5, 99.5, LEVELS))
                pts = O.section(V[:, [iu, iv, iw]], np.asarray(mesh[1]), levels, box, into=into)
            op[key] = {"points": pts or O.trace(L[:, iu], L[:, iv], into=into)}
    return out
