# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""One fitter for every operation list: the numbers that are from the scan, all at once, against all of the scan.

Each scan point should lie on the part's surface, so its signed distance from the part should be zero. The fitter
moves the free numbers to make that so in the least-squares sense, with a loss that stops points the part does not
explain (noise, something the list leaves out) from dragging it. A number the user gave, an assumed one and a fixed
one stay as they are. Nothing here knows a shape: a new outline or operation needs no fitting code.

It finds the nearest good answer, not the best one anywhere: starting numbers a millimetre off are pulled in, ones
several millimetres off can settle on a wrong answer (which the check then reports). So the list's starting numbers
should be measured ones, not guesses."""
import copy
import json
import re
import time

import numpy as np

from scandalous.cad.operations import distance as D
from scandalous.cad.operations.oplist import free, normalise, values

POINTS = 60000          # scan points the fit is run on (the check and the grade use all of them)
SCALE = 0.15            # mm: a point further off than this pulls less and less
STEP = 2e-3             # the step a number is nudged by to see what it changes, as a share of its size (at least of 1)
EVALS = 120
TRUST = 6.0             # mm or degrees: a number is not moved further than this from where it started (no scan point
                        # holds a face that has left the part, so without it a lost number runs off)


KEPT = 8                # distances kept for each operation: where the fit stands, and the last few nudges


class _Distance:
    """distance.of_part for one list and one set of points, asked again and again with one number nudged: an
    operation none of whose numbers moved is not worked out again. The same arithmetic, so the same answer."""

    def __init__(self, ops, X):
        self.ops, self.X = ops, X
        self.uses = [[k for k in ops["numbers"] if re.search(r"(?<![A-Za-z0-9_])%s(?![A-Za-z0-9_])" % re.escape(k), text)]
                     for text in (json.dumps(op) for op in ops["operations"])]
        self.kept = [{} for _ in ops["operations"]]

    def __call__(self, known):
        d = None
        for op, uses, kept in zip(self.ops["operations"], self.uses, self.kept):
            key = tuple(known[k] for k in uses)
            di = kept.pop(key, None)
            if di is None:
                di = D.of_operation(op, known, self.X)
                if len(kept) >= KEPT:
                    kept.pop(next(iter(kept)))                                # the one asked for longest ago
            kept[key] = di
            d = di if d is None else (np.minimum(d, di) if op["do"] == "add" else np.maximum(d, -di))
        return d


def _least(ops, known, X, names, scale=SCALE):
    from scipy.optimize import least_squares
    if not names:
        return known, 0
    x0 = np.array([known[k] for k in names], float)
    start = np.array([ops["numbers"][k]["value"] for k in names], float)
    lo = np.maximum([ops["numbers"][k].get("least", -np.inf) for k in names], start - TRUST)
    hi = np.minimum([ops["numbers"][k].get("most", np.inf) for k in names], start + TRUST)
    x0 = np.clip(x0, lo + 1e-6, hi - 1e-6)
    part = _Distance(ops, X)
    r = least_squares(lambda x: part(values(ops, x, names)), x0, bounds=(lo, hi), loss="soft_l1",
                      f_scale=scale, diff_step=STEP, x_scale="jac", max_nfev=EVALS)
    return values(ops, r.x, names), int(r.nfev)


def fit(ops, Q, points=POINTS, seed=0, log=None, mesh=None):
    """An operation list against a scan's points Q (N, 3, part frame) -> {"list": the list with its fitted numbers,
    "built": the same with every traced outline read from the scan (what the distance and the solid are taken from),
    "evaluations", "seconds"}. A list with traced outlines is fitted twice: its outlines are read again in the frame
    the first fit found. mesh: the scan's closed mesh (V, F) in the part frame, when there is one (distance.resolve)."""
    t0 = time.time()
    ops = normalise(ops)
    Q = np.asarray(Q, float)
    X = Q if len(Q) <= points else Q[np.random.default_rng(seed).choice(len(Q), points, replace=False)]
    known, names, evals = values(ops), free(ops), 0
    rounds = 2 if D.traced(ops) else 1
    for k in range(rounds):
        built = D.resolve(ops, known, Q, mesh)
        known, n = _least(built, known, X, names)
        evals += n
        if log:
            log("fitted %d numbers to %d points%s" % (len(names), len(X), "" if rounds == 1 else " (round %d of 2)" % (k + 1)))
    out, built = copy.deepcopy(ops), copy.deepcopy(built)
    for target in (out, built):
        for name, v in known.items():
            target["numbers"][name]["value"] = round(float(v), 4)
    return {"list": out, "built": built, "evaluations": evals, "seconds": round(time.time() - t0, 1)}
