# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Scan -> CAD from an operation list: the part as CAD itself says it, fitted to the scan and checked against it.

A part is an ordered list of operations: push an outline through, adding or cutting, in any plane (oplist, outlines).
Its numbers are named, shared and related, and say where they are from. One function gives any point's distance from
the part (distance); one fitter sets every number that is from the scan (fit); one builder makes the solid (solid);
one check says what is left, both ways (check). None of them knows a shape, so a part the list can say needs no new
code: a new outline or operation is added once, to distance and solid, and is fitted and checked like the rest.

Who writes the list is a separate matter: the AI model, from pictures of the scan (author, views), or a person."""
import time

import numpy as np

from scandalous.cad.operations import author, check, distance, solid, views
from scandalous.cad.operations.fit import fit
from scandalous.cad.operations.oplist import dump, free, load, normalise, number, values
from scandalous.cad.operations.words import panel

__all__ = ["author", "views", "check", "distance", "solid", "fit", "dump", "free", "load", "normalise", "number", "values",
           "part_frame", "kept_frame", "keep_frame", "to_board", "model", "summary", "panel", "ABOVE"]

ABOVE = 1.5             # mm above the board below which points are the board, not the part (as the grade has it)


def part_frame(P):
    """The frame an operation list is written in, from the scan's points in the board frame -> (R, o): x and y along
    the part's sides, z up, the origin under the middle of its body on its underside."""
    from scandalous.cad import describe as D
    body = D.fit_body(P)
    return body.R, body.c - body.R[:, 2] * body.size[2] / 2


def _mark(P):
    """What tells one scan's points from another's, for knowing a kept frame is still this scan's."""
    P = np.asarray(P)
    return [int(len(P))] + [round(float(v), 2) for v in np.r_[P.min(0), P.max(0)]]


def kept_frame(ops, P):
    """The frame a list was written in, as it was kept in the list ("part_frame") -> (R, o), or None when the list
    has none or it was kept for other points (the scan was cleaned or posed again since)."""
    k = (ops or {}).get("part_frame")
    if not isinstance(k, dict) or k.get("of") != _mark(P):
        return None
    try:
        R, o = np.array(k["axes"], float).T, np.array(k["origin"], float)
    except (KeyError, TypeError, ValueError):
        return None
    return (R, o) if R.shape == (3, 3) and o.shape == (3,) else None


def keep_frame(ops, P, frame):
    """Write the frame into the list: a list is only right in the frame it was written in, and working the frame
    out again is the slowest step of a fit (and on a part as wide as it is long it can come out turned)."""
    R, o = frame
    ops["part_frame"] = {"axes": [[round(float(v), 9) for v in a] for a in np.asarray(R).T],
                         "origin": [round(float(v), 6) for v in o], "of": _mark(P)}
    return ops


def to_board(shape, R, o):
    """A solid in the part frame -> in the board frame."""
    import cadquery as cq
    from scipy.spatial.transform import Rotation
    rv = Rotation.from_matrix(R).as_rotvec()
    ang = float(np.linalg.norm(rv))
    if ang > 1e-9:
        shape = shape.rotate(cq.Vector(0, 0, 0), cq.Vector(*(rv / ang)), np.degrees(ang))
    return shape.translate(cq.Vector(*o))


def model(ops, P, log=None, keep_built=False, mesh=None, frame=None):
    """An operation list and a scan's points P (board frame) -> dict: "solid" (board frame), "list" (with its fitted
    numbers), "check", "grade" (the same grade every modeller is read by), "skipped", "summary", "seconds".
    mesh: the scan's closed mesh (V, F) in the board frame, when it has one: traced outlines are cut from it.
    frame: part_frame(P) when the caller has it already (it is half a minute on a scan of millions of points)."""
    from scandalous.cad import describe as D
    t0 = time.time()
    R, o = frame if frame is not None else part_frame(P)
    Q = (np.asarray(P, float) - o) @ R
    Q = Q[np.asarray(P)[:, 2] > ABOVE]
    if mesh is not None:
        mesh = ((np.asarray(mesh[0], float) - o) @ R, np.asarray(mesh[1]))
    f = fit(ops, Q, log=log, mesh=mesh)
    shape, skipped = solid.of_part(f["built"], values(f["built"]))
    if log:
        log("checking the part against the scan, both ways")
    c = check.run(f["built"], shape, Q)
    board = to_board(shape, R, o)
    g = D.grade(board, P)
    out = {"solid": board, "list": f["list"], "check": c, "grade": g, "skipped": skipped,
           "seconds": round(time.time() - t0, 1)}
    if keep_built:                                          # with its traced outlines read: what the solid is made from
        out["built"] = f["built"]
    out["summary"] = summary(out)
    return out


def summary(r):
    """What was made, in plain lines: the part, its numbers with where each is from, and the check."""
    ops, g = r["list"], r["grade"]
    lines = ["%s: %d operations, %d numbers (%d fitted to the scan)" % (
        ops.get("part", "part"), len(ops["operations"]), len(ops["numbers"]), len(free(ops)))]
    lines.append("  scan against the solid: %.0f%% within 0.15 mm, %.0f%% within 0.3 mm, median %.3f mm, %.2f%% beyond 1 mm" % (
        100 * g["within"], 100 * g["within2"], g["median"], 100 * g["far"]))
    for name, n in ops["numbers"].items():
        lines.append("  %-14s %9.2f  %s" % (name, n["value"], "fitted to the scan" if name in free(ops) else
                                            "fixed" if n["from"] == "scan" else "you said" if n["from"] == "user" else "assumed"))
    lines.append(check.text(r["check"]))
    lines += ["  " + s for s in r["skipped"]]
    return "\n".join(lines)
