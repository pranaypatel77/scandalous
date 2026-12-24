# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""What a fitted operation list leaves unexplained, both ways, said so that its author can act on it.

One number for the whole part hides a missing feature: the large faces carry it (a tray without its lid step still
has 95% of its scan within 0.3 mm). So the check reports places:
  unexplained   scan points the part does not explain, in clusters: where, how large, which side of the surface
                (outside: the part lacks material there; inside: it has too much), and the operation they are next to
  unsupported   the part's surface that is open to view (clear along its normal and round it) with no scan on it:
                material the list has and the part does not. The fitter cannot see this; it only pulls the surface to
                the points there are.
  by operation  how well the points next to each operation lie on it"""
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from scandalous.cad.operations import distance as D
from scandalous.cad.operations.oplist import values

OFF = 0.5               # mm: a scan point further than this from the part is not explained by it
REACH = 0.6             # mm: the part's surface with no scan point this near is not seen
CELL = 1.0              # mm: points and surface are gathered into places on a grid of this size
VIEW = 25.0             # degrees: the surface is open to view when it is clear along its normal and this far round it
LOOK = 70.0             # mm: how far a view is followed
POINTS = 300000         # scan points the check is run on
SHARE = 0.25            # a place is unexplained when this share of the scan there is off the part (a dense scan has
                        # stray points everywhere; a few among many are noise, not a place)


def by_operation(ops, X):
    known = values(ops)
    miss, which = np.abs(D.of_part(ops, known, X)), D.nearest(ops, known, X)
    return [{"name": op["name"], "points": int((which == i).sum()), "median": float(np.median(miss[which == i])),
             "within": float(np.mean(miss[which == i] < 0.3))}
            for i, op in enumerate(ops["operations"]) if (which == i).any()]


def _places(Y, cell):
    """Points gathered into connected places -> the place of each point (0: none)."""
    lo = Y.min(0) - cell
    ijk = np.floor((Y - lo) / cell).astype(int)
    grid = np.zeros(ijk.max(0) + 2, bool)
    grid[tuple(ijk.T)] = True
    lab, n = ndimage.label(grid, structure=np.ones((3, 3, 3)))
    return lab[tuple(ijk.T)], n


def unexplained(ops, X, off=OFF, least=40):
    """Clusters of scan points the part does not explain, the largest first."""
    known = values(ops)
    d = D.of_part(ops, known, X)
    far = np.abs(d) > off
    if not far.any():
        return []
    lo = X.min(0) - CELL                                                       # where enough of the scan is off
    cell = lambda Z: tuple(np.floor((Z - lo) / CELL).astype(int).T)
    size = np.floor((X.max(0) - lo) / CELL).astype(int) + 2
    every, off_ = np.zeros(size, np.int32), np.zeros(size, np.int32)
    np.add.at(every, cell(X), 1)
    np.add.at(off_, cell(X[far]), 1)
    far &= ((off_ >= 3) & (off_ >= SHARE * every))[cell(X)]
    if not far.any():
        return []
    Y, dy = X[far], d[far]
    place, n = _places(Y, CELL)
    which = D.nearest(ops, known, Y)
    out = []
    for k in range(1, n + 1):
        m = place == k
        if m.sum() >= least:
            out.append({"points": int(m.sum()), "share": float(m.sum() / len(X)), "at": Y[m].mean(0).round(1).tolist(),
                        "size": (Y[m].max(0) - Y[m].min(0)).round(1).tolist(),
                        "side": "outside" if dy[m].mean() > 0 else "inside", "by": float(abs(dy[m].mean())),
                        "next_to": ops["operations"][np.bincount(which[m]).argmax()]["name"]})
    return sorted(out, key=lambda c: -c["points"])


def unsupported(ops, shape, X, floor=2.0, spacing=0.3, least=25):
    """The part's surface (shape: its solid, part frame) that is open to view with no scan on it -> (patches, the
    largest first; the share of its surface with scan on it). Below `floor` nothing is expected: the part lies there."""
    from scandalous.cad.describe import surface_samples
    known = values(ops)
    spacing = max(spacing, float(np.sqrt(shape.Area() / 200000)))            # a large part: no more samples, further apart
    S, N = surface_samples(shape, spacing=spacing, normals=True)
    S, N = S[S[:, 2] > floor], N[S[:, 2] > floor]
    seen = cKDTree(X).query(S, workers=-1)[0] < REACH
    U, NU = S[~seen], N[~seen]
    if not len(U):
        return [], 1.0
    a = np.cross(NU, [0.0, 0.0, 1.0])
    a[np.linalg.norm(a, axis=1) < 1e-6] = [1.0, 0.0, 0.0]
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = np.cross(NU, a)
    c, s = np.cos(np.radians(VIEW)), np.sin(np.radians(VIEW))
    clear = np.zeros(len(U), int)
    for d in [NU] + [c * NU + s * (np.cos(t) * a + np.sin(t) * b) for t in np.radians([0, 90, 180, 270])]:
        hit = np.zeros(len(U), bool)
        for t in np.arange(0.6, LOOK, 0.5):                                    # along the view until the part is in the way
            m = ~hit
            if not m.any():
                break
            hit[m] = D.of_part(ops, known, U[m] + 0.3 * NU[m] + t * d[m]) < -0.05
        clear += ~hit
    Y = U[clear >= 4]
    out = []
    if len(Y):
        place, n = _places(Y, CELL)
        which = D.nearest(ops, known, Y)
        for k in range(1, n + 1):
            m = place == k
            if m.sum() >= least:
                out.append({"area": float(m.sum() * spacing ** 2), "at": Y[m].mean(0).round(1).tolist(),
                            "size": (Y[m].max(0) - Y[m].min(0)).round(1).tolist(),
                            "on": ops["operations"][np.bincount(which[m]).argmax()]["name"]})
    return sorted(out, key=lambda p: -p["area"]), float(seen.mean())


def run(ops, shape, X):
    """The whole check of a fitted list (its "built" form) -> dict: by_operation, unexplained, unsupported, seen."""
    X = np.asarray(X, float)
    if len(X) > POINTS:
        X = X[np.random.default_rng(0).choice(len(X), POINTS, replace=False)]
    patches, seen = unsupported(ops, shape, X)
    return {"by_operation": by_operation(ops, X), "unexplained": unexplained(ops, X), "unsupported": patches, "seen": seen}


def text(check, most=6):
    """The check in plain lines."""
    lines = ["  %-28s %7d points, median miss %.3f mm, %3.0f%% within 0.3 mm" % (
        r["name"], r["points"], r["median"], 100 * r["within"]) for r in check["by_operation"]]
    u = check["unexplained"]
    lines.append("  not explained by the part: %d place(s), %.2f%% of the scan" % (len(u), 100 * sum(c["share"] for c in u)))
    for c in u[:most]:
        lines.append("    %d points at (%.1f, %.1f, %.1f), %.1f x %.1f x %.1f mm, %s the part by %.2f mm, next to: %s" % (
            c["points"], *c["at"], *c["size"], c["side"], c["by"], c["next_to"]))
    p = check["unsupported"]
    lines.append("  open to view with no scan on it: %d patch(es), %.0f mm2" % (len(p), sum(q["area"] for q in p)))
    for q in p[:most]:
        lines.append("    %.0f mm2 at (%.1f, %.1f, %.1f), %.1f x %.1f x %.1f mm, on: %s" % (q["area"], *q["at"], *q["size"], q["on"]))
    return "\n".join(lines)
