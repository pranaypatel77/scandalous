# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Outlines: the flat shapes an operation pushes through. Each is measured (its signed distance in the plane) and
drawn (a cadquery sketch) from the same few values, so what is fitted is what is built.

    {"circle": [cu, cv, d]}                     {"rectangle": [cu, cv, w, h, corner radius]}
    {"u": [cu, bottom, width, top]}             a slot with a half round at its bottom, open towards `top`
    {"offset": [outline, d]}                    another outline moved out by d (in by -d)
    {"points": [[u, v], ...]}                   any closed outline
    {"traced": {"z": [lo, hi], ...}}            the scan's own outline, seen square to the operation's plane, of
                                                the points within those limits: for a shape no simple outline says.
                                                "into": d carries its lowest edge d further down, into what it stands on"""
import functools

import numpy as np

from scandalous.cad.operations.oplist import number

CELL = 0.4              # mm: the cell a traced outline is read on
TRACE = 0.25            # mm: a traced outline is straightened to within this
MANY = 24               # corners: an outline of more points than this is measured from a map of it, not edge by edge
FINE = 0.1              # mm: the cell of that map (it is read between cells, so it is good to a few hundredths)
MARGIN = 5.0            # mm: how far round the outline the map reaches; further out the distance is only roughly right


def shape(outline, known):
    """An outline with its numbers worked out and offsets folded in -> (kind, values...), and what is left of an
    offset that cannot be folded in (an offset of points)."""
    (kind, a), = outline.items()
    if kind == "offset":
        k, extra = shape(a[0], known)
        d = number(a[1], known)
        if k[0] == "circle":
            return ("circle", k[1], k[2], k[3] + 2 * d), extra
        if k[0] == "rectangle":
            return ("rectangle", k[1], k[2], k[3] + 2 * d, k[4] + 2 * d, max(k[5] + d, 0.0)), extra
        if k[0] == "u":
            return ("u", k[1], k[2] - d, k[3] + 2 * d, k[4]), extra
        return k, extra + d
    if kind == "points":
        return ("points", tuple((number(q[0], known), number(q[1], known)) for q in a)), 0.0
    if kind == "traced":
        raise ValueError("a traced outline is read from the scan before it is used")
    return (kind,) + tuple(number(e, known) for e in a), 0.0


def _rectangle(u, v, cu, cv, w, h, r):
    r = min(max(r, 0.0), 0.5 * min(w, h))
    q = np.abs(np.c_[u - cu, v - cv]) - [w / 2 - r, h / 2 - r]
    return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) - r


def _points(u, v, pts):
    pts = np.asarray(pts, float)
    q = np.c_[u, v]
    d = np.full(len(q), np.inf)
    inside = np.zeros(len(q), bool)
    for p0, p1 in zip(pts, np.roll(pts, -1, axis=0)):
        e, w = p1 - p0, q - p0
        t = np.clip((w @ e) / max(e @ e, 1e-12), 0, 1)
        d = np.minimum(d, np.linalg.norm(w - t[:, None] * e, axis=1))
        cross = (p0[1] <= q[:, 1]) != (p1[1] <= q[:, 1])
        with np.errstate(divide="ignore", invalid="ignore"):
            at = p0[0] + (q[:, 1] - p0[1]) * e[0] / e[1]
        inside ^= cross & (q[:, 0] < at)
    return np.where(inside, -d, d)


@functools.lru_cache(maxsize=16)
def _map(pts):
    """A long outline as a map of signed distance: -> (corner of the map, cell, the map). A traced outline has
    hundreds of corners and is asked about millions of points; edge by edge that is minutes."""
    import cv2
    from scipy import ndimage
    p = np.asarray(pts, float)
    lo, hi = p.min(0) - MARGIN, p.max(0) + MARGIN
    cell = max(FINE, float(np.sqrt(np.prod(hi - lo) / 8e6)))
    size = np.ceil((hi - lo) / cell).astype(int) + 1
    inside = np.zeros((size[1], size[0]), np.uint8)
    cv2.fillPoly(inside, [np.round((p - lo) / cell).astype(np.int32)], 1)
    inside = inside.T.astype(bool)
    d = np.where(inside, 0.5 - ndimage.distance_transform_edt(inside), ndimage.distance_transform_edt(~inside) - 0.5)
    return lo, cell, (d * cell).astype(np.float32)


def _mapped(u, v, pts):
    from scipy import ndimage
    lo, cell, d = _map(pts)
    q = (np.c_[u, v] - lo) / cell
    top = np.array(d.shape) - 1
    near = np.clip(q, 0, top)
    out = ndimage.map_coordinates(d, near.T, order=1, mode="nearest")
    return out + np.linalg.norm(q - near, axis=1) * cell                      # beyond the map: at least this far


def distance(k, extra, u, v):
    """Signed distance of points (u, v) from a worked-out outline: negative inside."""
    if k[0] == "circle":
        d = np.hypot(u - k[1], v - k[2]) - k[3] / 2
    elif k[0] == "rectangle":
        d = _rectangle(u, v, *k[1:])
    elif k[0] == "u":
        cu, bottom, width, top = k[1:]
        r = width / 2
        d = np.hypot(u - cu, v - (bottom + r)) - r
        if top > bottom + r:
            d = np.minimum(d, _rectangle(u, v, cu, (bottom + r + top) / 2, width, top - bottom - r, 0.0))
    else:
        d = _mapped(u, v, k[1]) if len(k[1]) > MANY else _points(u, v, k[1])
    return d - extra


def sketch(k, extra):
    """The same outline as a cadquery sketch."""
    import cadquery as cq
    if extra:
        raise ValueError("an offset of an outline of points is measured but cannot be built yet")
    if k[0] == "circle":
        return cq.Sketch().push([(k[1], k[2])]).circle(k[3] / 2)
    if k[0] == "rectangle":
        cu, cv, w, h, r = k[1:]
        s = cq.Sketch().push([(cu, cv)]).rect(w, h)
        r = min(r, 0.49 * min(w, h))
        return s.reset().vertices().fillet(r) if r > 0.05 else s
    if k[0] == "u":
        cu, bottom, width, top = k[1:]
        r = width / 2
        s = cq.Sketch().push([(cu, bottom + r)]).circle(r)
        if top > bottom + r:
            s = s.reset().push([(cu, (bottom + r + top) / 2)]).rect(width, top - bottom - r)
        return s.clean()
    return cq.Sketch().polygon([tuple(q) for q in k[1]] + [tuple(k[1][0])])


def trace(u, v, cell=CELL, tol=TRACE, into=0.0):
    """The outline of points seen square to (u, v) -> a closed outline [[u, v], ...]. Gaps between scan lines are
    closed and only the largest piece is kept. into: where the outline reaches its lowest edge (it stands on
    something the limits left out) it is carried that far further down, so the two join; an arch above stays open."""
    import cv2
    from scipy import ndimage
    if len(u) < 50:
        raise ValueError("too little of the scan is there to trace an outline")
    lo = np.array([u.min(), v.min()]) - 4 * cell
    size = np.ceil((np.array([u.max(), v.max()]) + 4 * cell - lo) / cell).astype(int)
    count = np.zeros(size, np.int32)
    ij = np.floor((np.c_[u, v] - lo) / cell).astype(int)
    np.add.at(count, (ij[:, 0], ij[:, 1]), 1)
    m = ndimage.binary_closing(np.pad(count > 0, 6), iterations=3)[6:-6, 6:-6]
    lab, n = ndimage.label(m)
    if n > 1:
        m = lab == 1 + int(np.argmax(ndimage.sum(m, lab, range(1, n + 1))))
    m = ndimage.binary_fill_holes(m)
    if into > 0:
        low = np.where(m.any(1), m.argmax(1), size[1])                         # each column's lowest filled cell
        feet = low <= low.min() + 2
        m = np.pad(m, ((0, 0), (int(np.ceil(into / cell)), 0)))
        m[feet, low.min():int(np.ceil(into / cell)) + low.min() + 1] = True
        lo = lo - [0, np.ceil(into / cell) * cell]
    cs, _ = cv2.findContours(m.T.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    p = cv2.approxPolyDP(max(cs, key=len), tol / cell, True).reshape(-1, 2).astype(float)
    if len(p) < 3:
        raise ValueError("no outline could be traced")
    return ((p + 0.5) * cell + lo).round(3).tolist()
